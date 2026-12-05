"""Part 1 analysis from runs/p1 JSON (raw copies in results/raw/...).

Writes:
  <out>/p1_configs.tsv   one row per config: effective bits, KL on score windows 16-63 with 95%
                         bootstrap CI, KL on pick windows 0-15, NLL, top-1 agreement, WikiText KL,
                         MMLU-Pro accuracy / letter-KL / McNemar counts, frontier share
  <out>/p1_slices.tsv    H4 matched-bits slices: paired bootstrap of KL differences (score windows)
Frontier: a config is on the KL vs effective-bits front if no other config has <= bits and lower KL.
'frontier share' = fraction of 2,000 bootstrap resamples of the 48 score windows in which it is on
the front (plan check 3, finding 6); the front itself is picked on the pick windows 0-15.
Usage: python scripts/analyze_p1.py RUN_DIR OUT_DIR
"""
import glob, json, os, sys
import numpy as np
run, outd = sys.argv[1], sys.argv[2]
os.makedirs(outd, exist_ok=True)
rng = np.random.default_rng(0)
B = 2000
rows = {}
for t in ("kl", "wiki", "mmlu"):
    for f in glob.glob(os.path.join(run, t, "*.json")):
        r = json.load(open(f)); rows.setdefault(r["config"], {})[t] = r
cfgs = [n for n in rows if n != "ref" and "kl" in rows[n] and "@" not in n and n != "rule:{}"]
KL = np.array([rows[n]["kl"]["kl_per_window"] for n in cfgs])           # (C, 64)
bits = np.array([rows[n]["kl"]["eff_bits"] for n in cfgs])
S = KL[:, 16:]; P = KL[:, :16]
idx = rng.integers(0, S.shape[1], (B, S.shape[1]))
boot = S[:, idx].mean(2)                                                 # (C, B)
# the front is drawn over real formats only: the m<k> scales (mantissa sweep) and int4f (16-level
# control) are probes, not formats, and are never on it (review round 1, F9)
real = np.array([not (n.split("/")[-1] in ("m0", "m1", "m2", "m3") or n.startswith("g:int4f/")) for n in cfgs])
def front(vals):
    return np.array([bool(real[i]) and not np.any(real & (bits <= bits[i]) & (vals < vals[i])) for i in range(len(vals))])
share = np.mean([front(boot[:, b]) for b in range(B)], axis=0)
pick_front = front(P.mean(1))

def fmt(v):
    return f"{v:.5g}" if isinstance(v, (float, np.floating)) else str(v)
cols = ["config", "eff_bits", "kl_score", "kl_lo", "kl_hi", "kl_pick", "on_pick_front", "front_share", "nll", "top1",
        "wiki_kl", "mmlu", "letter_kl", "b_ref_only", "c_q_only"]
lines = ["\t".join(cols)]
order = np.lexsort((S.mean(1), bits))
for i in order:
    n = cfgs[i]; r = rows[n]; lo, hi = np.percentile(boot[i], [2.5, 97.5])
    d = dict(config=n, eff_bits=bits[i], kl_score=S[i].mean(), kl_lo=lo, kl_hi=hi, kl_pick=P[i].mean(),
             on_pick_front=bool(pick_front[i]), front_share=share[i],
             nll=np.mean(r["kl"]["nll_per_window"][16:]), top1=np.mean(r["kl"]["top1_agree_per_window"][16:]),
             wiki_kl=r.get("wiki", {}).get("kl_mean", ""), mmlu=r.get("mmlu", {}).get("acc", ""),
             letter_kl=r.get("mmlu", {}).get("letter_kl_mean", ""), b_ref_only=r.get("mmlu", {}).get("b_ref_only", ""),
             c_q_only=r.get("mmlu", {}).get("c_q_only", ""))
    lines.append("\t".join(fmt(d[c]) for c in cols))
open(os.path.join(outd, "p1_configs.tsv"), "w").write("\n".join(lines) + "\n")

# H4 matched-bits slices (paired bootstrap of the per-window KL difference, score windows)
SLICES = {4.125: ["g:{e}/128/bf16", "g:{e}/64/e8m0", "g:{e}/64/e4m3"],
          4.25: ["g:{e}/64/bf16", "g:{e}/32/e8m0", "g:{e}/32/e4m3"],
          4.5: ["g:{e}/32/bf16", "g:{e}/16/e8m0", "g:{e}/16/e4m3"]}
pos = {n: i for i, n in enumerate(cfgs)}
sl = ["bits\telem\ta\tb\tkl_a\tkl_b\tdiff_b_minus_a\tlo\thi\tverdict"]
for bt, pats in SLICES.items():
    for e in ("int4", "e2m1", "nf4"):
        names = [p.format(e=e) for p in pats]
        if not all(n in pos for n in names):
            continue
        for a, b in [(names[0], names[1]), (names[0], names[2]), (names[1], names[2])]:
            da = S[pos[b]] - S[pos[a]]
            bd = da[idx].mean(1); lo, hi = np.percentile(bd, [2.5, 97.5])
            v = "b better" if hi < 0 else ("a better" if lo > 0 else "no resolved difference")
            sl.append("\t".join(fmt(x) for x in (bt, e, a, b, S[pos[a]].mean(), S[pos[b]].mean(), da.mean(), lo, hi, v)))
open(os.path.join(outd, "p1_slices.tsv"), "w").write("\n".join(sl) + "\n")

# scale mantissa: m0..m3 = 0..3 mantissa bits, round to nearest, free exponent, same clip search.
# frac_mk = share of the E8M0 -> E4M3 KL gap closed by k mantissa bits. The baseline is E8M0 (fair
# search: round up or one or two steps down), not m0: m0 rounds c * amax to the nearest power of two
# with clip factors c <= 1, so it never gets the round-up candidate and is a weaker search (m0 is
# worse than E8M0 in every row). m3 lands within 0.006 of E4M3 (review round 1, F1).
mt = ["elem\tblock\tm0\tm1\tm2\tm3\te8m0\te4m3\tfrac_m1\tfrac_m2"]
for e in ("int4", "e2m1", "nf4"):
    for b in (16, 32, 64):
        ns = [f"g:{e}/{b}/{x}" for x in ("m0", "m1", "m2", "m3", "e8m0", "e4m3")]
        if not all(n in pos for n in ns):
            continue
        k = [S[pos[n]].mean() for n in ns]
        mt.append("\t".join(fmt(x) for x in [e, b] + k + [(k[4] - k[1]) / (k[4] - k[5]), (k[4] - k[2]) / (k[4] - k[5])]))
open(os.path.join(outd, "p1_mantissa.tsv"), "w").write("\n".join(mt) + "\n")

# per-type sensitivity
sens = ["type\tkl_score\tlo\thi"]
for n in sorted(r for r in rows if "@" in r):
    k = np.array(rows[n]["kl"]["kl_per_window"])[16:]; bd = k[idx].mean(1); lo, hi = np.percentile(bd, [2.5, 97.5])
    sens.append(f"{n}\t{k.mean():.5g}\t{lo:.5g}\t{hi:.5g}")
open(os.path.join(outd, "p1_sensitivity.tsv"), "w").write("\n".join(sens) + "\n")
ref = rows.get("ref", {})
json.dump({t: {k: v for k, v in ref[t].items() if not k.endswith("window")} for t in ref},
          open(os.path.join(outd, "p1_ref.json"), "w"), indent=1)
print("configs", len(cfgs), "->", outd)

# P1-E6 metric guard: rank agreement between chat KL (score windows), WikiText KL and MMLU-Pro
# (letter-KL and accuracy) over the configs that have each pair (Spearman, average ranks)
def _rank(v):
    v = np.asarray(v, float); o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(len(v))
    for x in np.unique(v):
        m = v == x; r[m] = r[m].mean()
    return r
def spearman(a, b):
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])
met = {"chat_kl": {n: S[pos[n]].mean() for n in cfgs},
       "wiki_kl": {n: rows[n]["wiki"]["kl_mean"] for n in cfgs if "wiki" in rows[n]},
       "mmlu_letter_kl": {n: rows[n]["mmlu"]["letter_kl_mean"] for n in cfgs if "mmlu" in rows[n]},
       "mmlu_err": {n: 1 - rows[n]["mmlu"]["acc"] for n in cfgs if "mmlu" in rows[n]}}
rk = ["a\tb\tn\tspearman"]
for a, b in [("chat_kl", "wiki_kl"), ("chat_kl", "mmlu_letter_kl"), ("chat_kl", "mmlu_err"), ("mmlu_letter_kl", "mmlu_err")]:
    common = [n for n in met[a] if n in met[b]]
    rk.append(f"{a}\t{b}\t{len(common)}\t{spearman([met[a][n] for n in common], [met[b][n] for n in common]):.3f}")
    c4 = [n for n in common if n.startswith("g:")]  # 4-bit rows only (int8 makes any ranking easy)
    rk.append(f"{a} (4-bit)\t{b}\t{len(c4)}\t{spearman([met[a][n] for n in c4], [met[b][n] for n in c4]):.3f}")
open(os.path.join(outd, "p1_rank.tsv"), "w").write("\n".join(rk) + "\n")

# MMLU-Pro paired comparisons on the same 2,500 items: a_only / b_only = items right under one
# config only; diff = acc_b - acc_a in points with a 95% normal interval from the paired counts
PAIRS = [("g:e2m1/32/e8m0ocp", "g:e2m1/32/e4m3", "scale format at 4.25 bits (MXFP4 vs E4M3 scale)"),
         ("g:e2m1/32/e4m3", "g:e2m1/16/e4m3", "block 32 -> 16 with E4M3 (4.25 -> 4.5 bits)"),
         ("g:e2m1/32/e8m0ocp", "g:e2m1/16/e4m3", "MXFP4 vs NVFP4-like"),
         ("g:e2m1/128/e4m3", "g:nf4/128/e4m3", "NF4 vs E2M1, block 128"),
         ("g:e2m1/32/e4m3", "g:nf4/32/e4m3", "NF4 vs E2M1, block 32"),
         ("g:e2m1/16/e4m3", "g:nf4/16/e4m3", "NF4 vs E2M1, block 16")]
mp = ["a\tb\twhat\ta_only\tb_only\tdiff_pt\tlo\thi"]
def _corr(n):
    f = os.path.join(run, "mmlu", n.replace(":", "_").replace("/", "_") + ".npz")
    return np.load(f)["correct"].astype(bool) if os.path.exists(f) else None
for a, b, what in PAIRS:
    ca, cb = _corr(a), _corr(b)
    if ca is None or cb is None:
        continue
    n = len(ca); x = int(np.sum(ca & ~cb)); y = int(np.sum(~ca & cb)); d = (y - x) / n
    se = np.sqrt(x + y - (y - x) ** 2 / n) / n
    mp.append(f"{a}\t{b}\t{what}\t{x}\t{y}\t{100 * d:.2f}\t{100 * (d - 1.96 * se):.2f}\t{100 * (d + 1.96 * se):.2f}")
open(os.path.join(outd, "p1_mmlu_pairs.tsv"), "w").write("\n".join(mp) + "\n")
