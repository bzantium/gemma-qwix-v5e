"""P2-4 (H7) tables: targeted fix (bf16 outlier rows) vs generic arms, from the P2-2 and P2-4 runs.

  python scripts/analyze_p2_4.py results/p2 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06

Later run dirs override earlier ones for the same config (the P2-4 dir holds the full-precision
GPTQ/AWQ reruns). Rules from the journal (Round 19), fixed before the runs:
  - each arm family picks its knob on windows 0-15 (lowest mean KL), and is scored on windows 16-63;
  - keep-k (whole tensors or whole types in bf16) is a curve: its Pareto front in (bits, score KL),
    anchored at RTN, interpolated linearly at the targeted row's bits;
  - half-gap rule: the targeted row must close at least half of the RTN -> family reference gap
    (score-window KL of the Part 1 reference rows: NVFP4-like 0.0854 for MXFP4, int4 g16 E4M3
    0.1217 for int4 g128 asym).

Writes p2_4_arms.tsv (every row: family, bits, KL all/pick/score with a window bootstrap 95%
interval, gap closed), p2_4_verdict.tsv (picked rows, paired window-bootstrap difference of the
targeted pick against each generic arm, keep-k at equal bits), p2_4_story.tsv (the Round 23 story
rule: GPTQ + Hadamard against the best targeted row) and p2_4_mmlu_pairs.tsv.
"""
import json, os, sys, glob
import numpy as np

outd, runs = sys.argv[1], sys.argv[2:]
os.makedirs(outd, exist_ok=True)
FMTS = {"g:int4a/128/bf16": "int4 g128 asym", "g:e2m1/32/e8m0ocp": "MXFP4"}
REF = {"g:int4a/128/bf16": 0.1217, "g:e2m1/32/e8m0ocp": 0.0854}
PICK, SCORE = slice(0, 16), slice(16, 64)
B = 2000
fn = lambda n: n.replace(":", "_").replace("/", "_")

kl, mmlu = {}, {}
for run in runs:
    for f in glob.glob(os.path.join(run, "kl", "*.json")):
        d = json.load(open(f))
        if "kl_per_window" in d:
            kl[d["config"]] = d
    for f in glob.glob(os.path.join(run, "mmlu", "*.npz")):
        mmlu[os.path.basename(f)[:-4]] = np.load(f)["correct"].astype(bool)
names = {fn(c): c for c in kl}
mmlu = {names.get(k, k): v for k, v in mmlu.items()}


def family(cfg, f):
    if cfg == f or cfg == "ptq:rtn:" + f:
        return "RTN", ""
    if cfg.startswith("ptq:rtn+orow") and cfg.endswith(":" + f):
        return "targeted", cfg.split("orow")[1].split(":")[0]
    if cfg.startswith("ptq:rtn+had") and cfg.endswith(":" + f):
        return "hadamard", "flagged" if "@" in cfg else "all"
    if cfg == "ptq:awq:" + f:
        return "awq", ""
    if cfg == "ptq:gptq:" + f:
        return "gptq", ""
    if cfg.startswith("ptq:gptq+") and cfg.endswith(":" + f):
        return "stacked", cfg.split(":")[1]
    if cfg.startswith("keep:" + f + ":top:"):
        return "keep-k", "top " + cfg.split(":")[-1]
    if cfg.startswith(f + "@"):
        q = set(cfg.split("@")[1].split("+"))
        restored = [t for t in ("q_einsum", "kv_einsum", "k_einsum", "attn_vec_einsum", "gate_proj", "up_proj",
                                "down_proj") if t not in q]
        return "keep-k", "type " + "+".join(restored)
    return None, None


rng = np.random.default_rng(0)
IDX = rng.integers(0, 48, (B, 48))   # one window resample shared by every row, so differences are paired
sc = lambda d: np.array(d["kl_per_window"])[SCORE]

rows, by = [], {}
for f, fname in FMTS.items():
    base = kl[f]
    rtn = sc(base).mean()
    gap = rtn - REF[f]
    for cfg, d in sorted(kl.items()):
        fam, knob = family(cfg, f)
        if fam is None or (fam == "RTN" and cfg != f):
            continue
        w = np.array(d["kl_per_window"])
        s = w[SCORE]
        boots = s[IDX].mean(1)
        r = dict(fmt=f, fname=fname, fam=fam, knob=knob, cfg=cfg, bits=d["eff_bits"], kl_all=w.mean(),
                 pick=w[PICK].mean(), score=s.mean(), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                 closed=(rtn - s.mean()) / gap, nll=d["nll_mean"], s=s)
        rows.append(r)
        by.setdefault((f, fam), []).append(r)

out = ["format\tfamily\tknob\tconfig\teff_bits\tkl_all\tkl_pick\tkl_score\tlo\thi\tgap_closed\tnll"]
for r in rows:
    out.append(f"{r['fname']}\t{r['fam']}\t{r['knob']}\t{r['cfg']}\t{r['bits']:.3f}\t{r['kl_all']:.5f}\t{r['pick']:.5f}"
               f"\t{r['score']:.5f}\t{r['lo']:.5f}\t{r['hi']:.5f}\t{r['closed']:.3f}\t{r['nll']:.4f}")
open(os.path.join(outd, "p2_4_arms.tsv"), "w").write("\n".join(out) + "\n")


def keepk_at(f, bits):
    pts = sorted([(r["bits"], r["score"]) for r in by.get((f, "keep-k"), [])] + [(by[(f, "RTN")][0]["bits"],
                                                                                 by[(f, "RTN")][0]["score"])])
    front, best = [], np.inf
    for b, k in pts:
        if k < best:
            front.append((b, k)); best = k
    if bits <= front[0][0]:
        return front[0][1]
    for (b0, k0), (b1, k1) in zip(front, front[1:]):
        if b0 <= bits <= b1:
            return k0 + (k1 - k0) * (bits - b0) / (b1 - b0)
    return front[-1][1]


ver = ["format\tarm\tpicked\teff_bits\tkl_score\tgap_closed\ttargeted_minus_arm\tlo\thi\tnote"]
for f, fname in FMTS.items():
    picks = {}
    for fam in ("targeted", "hadamard", "awq", "gptq", "stacked"):
        if (f, fam) in by:
            picks[fam] = min(by[(f, fam)], key=lambda r: r["pick"])
    if "targeted" not in picks:
        continue
    t = picks["targeted"]
    for fam, r in picks.items():
        d = (t["s"] - r["s"])[IDX].mean(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        note = "same row" if r is t else ("targeted better" if hi < 0 else "arm better" if lo > 0 else "not resolved")
        ver.append(f"{fname}\t{fam}\t{r['cfg']}\t{r['bits']:.3f}\t{r['score']:.5f}\t{r['closed']:.3f}"
                   f"\t{t['score'] - r['score']:+.5f}\t{lo:+.5f}\t{hi:+.5f}\t{note}")
    k = keepk_at(f, t["bits"])
    ver.append(f"{fname}\tkeep-k at equal bits\tinterpolated\t{t['bits']:.3f}\t{k:.5f}"
               f"\t{(by[(f, 'RTN')][0]['score'] - k) / (by[(f, 'RTN')][0]['score'] - REF[f]):.3f}"
               f"\t{t['score'] - k:+.5f}\t\t\tPareto front of whole-tensor/type restores")
    ver.append(f"{fname}\thalf-gap rule\t{t['cfg']}\t\t\t{t['closed']:.3f}\t\t\t\t"
               f"{'passes' if t['closed'] >= 0.5 else 'fails'} (reference {REF[f]})")
ver.append("")
ver.append("format\ttargeted_row\teff_bits\tkl_score\tvs\tdiff\tlo\thi\tnote")
for f, fname in FMTS.items():
    for t in sorted(by.get((f, "targeted"), []), key=lambda r: r["bits"]):
        for fam in ("gptq", "awq"):
            for r in by.get((f, fam), []):
                d = (t["s"] - r["s"])[IDX].mean(1)
                lo, hi = np.percentile(d, [2.5, 97.5])
                note = "targeted better" if hi < 0 else "arm better" if lo > 0 else "not resolved"
                ver.append(f"{fname}\t{t['cfg']}\t{t['bits']:.3f}\t{t['score']:.5f}\t{fam} @ {r['bits']:.3f} bits"
                           f"\t{t['score'] - r['score']:+.5f}\t{lo:+.5f}\t{hi:+.5f}\t{note}")
        k = keepk_at(f, t["bits"])
        ver.append(f"{fname}\t{t['cfg']}\t{t['bits']:.3f}\t{t['score']:.5f}\tkeep-k at equal bits\t{t['score'] - k:+.5f}\t\t\t")
open(os.path.join(outd, "p2_4_verdict.tsv"), "w").write("\n".join(ver) + "\n")

# Story rule (journal Round 23, fixed before the MXFP4 GPTQ + Hadamard run): targeted candidates are
# RTN + bf16 rows at every f and GPTQ + bf16 rows at f = 1%; the best is the lowest KL on windows 0-15.
# d = KL(GPTQ + Hadamard) - KL(best targeted) on windows 16-63, paired bootstrap 95% interval.
# Interval entirely below 0: story A; otherwise story D. Run for both formats; the rule reads MXFP4.
st = ["format\tbest_targeted\tbits\tkl_pick\tkl_score\tgptq+had_bits\tgptq+had_score\td\tlo\thi\tstory"]
for f, fname in FMTS.items():
    cands = by.get((f, "targeted"), []) + [r for r in by.get((f, "stacked"), []) if r["knob"] == "gptq+orow0.01"]
    had = [r for r in by.get((f, "stacked"), []) if r["knob"] == "gptq+had"]
    if not cands or not had:
        continue
    t, h = min(cands, key=lambda r: r["pick"]), had[0]
    d = (h["s"] - t["s"])[IDX].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    st.append(f"{fname}\t{t['cfg']}\t{t['bits']:.3f}\t{t['pick']:.5f}\t{t['score']:.5f}\t{h['bits']:.3f}\t{h['score']:.5f}"
              f"\t{h['score'] - t['score']:+.5f}\t{lo:+.5f}\t{hi:+.5f}\t{'A' if hi < 0 else 'D'}")
open(os.path.join(outd, "p2_4_story.tsv"), "w").write("\n".join(st) + "\n")
print("\n".join(st)); print()

mp = ["a\tb\ta_only\tb_only\tdiff_pt\tlo\thi"]
for f in FMTS:
    others = [c for c in mmlu if c.endswith(":" + f) and c.startswith("ptq:") and c != "ptq:rtn:" + f]
    for a in [f] + ["ptq:gptq:" + f]:
        for b in others:
            if a == b or a not in mmlu:
                continue
            ca, cb = mmlu[a], mmlu[b]
            n = len(ca); x = int(np.sum(ca & ~cb)); y = int(np.sum(~ca & cb)); dd = (y - x) / n
            se = np.sqrt(x + y - (y - x) ** 2 / n) / n
            mp.append(f"{a}\t{b}\t{x}\t{y}\t{100 * dd:.2f}\t{100 * (dd - 1.96 * se):.2f}\t{100 * (dd + 1.96 * se):.2f}")
open(os.path.join(outd, "p2_4_mmlu_pairs.tsv"), "w").write("\n".join(mp) + "\n")
print("\n".join(out)); print(); print("\n".join(ver)); print(); print("\n".join(mp))
