"""P3-1 / P3-4 / P3-6 tables from the full-model runs.

  python scripts/analyze_p3_1.py results/p3 results/raw/v5e-p3-1-2026-12-06/p3_1.jsonl [results/raw/v5e-p3-4-6-2026-12-06/p3_4_6.jsonl]

p3_1_decode.tsv: per format and batch, ms per token, tokens/s, ratio to int8 per channel, HBM after
load; p3_1_maxbatch.tsv: largest batch at 8k context; p3_4_rotation.tsv: paired reps of the kernel
without and with the online rotation (median of the per-rep ratio); p3_6.tsv: kernel vs XLA path.
"""
import json, os, sys, statistics as st
outd = sys.argv[1]; os.makedirs(outd, exist_ok=True)
rows = [json.loads(l) for l in open(sys.argv[2])]
NAME = {"int8pc": "int8 per channel (XLA)", "int4pc": "int4 per channel (XLA)", "g128x": "int4 g128 asym (XLA, best path)",
        "k128": "int4 g128 asym (kernel)", "k128+had": "int4 g128 asym + rotation (kernel)",
        "kpc": "int4 per channel (kernel)", "k32": "int4 g32 sym (kernel)"}
dec = [r for r in rows if "error" not in r and not r.get("maxbatch")]
i8 = {r["batch"]: r["ms_per_token"] for r in dec if r["spec"] == "int8pc"}
out = ["format\tbatch\tms_per_token\ttokens_per_s\tvs_int8\thbm_after_load_GiB"]
for r in dec:
    out.append(f"{NAME[r['spec']]}\t{r['batch']}\t{r['ms_per_token']:.2f}\t{r['tokens_per_s']:.1f}\t{i8[r['batch']] / r['ms_per_token']:.2f}\t{r['hbm_after_load_GiB']:.2f}")
open(os.path.join(outd, "p3_1_decode.tsv"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
mb = ["format\tmax_batch_8k\tfirst_fail\tms_per_token\ttokens_per_s\thbm_after_load_GiB"]
for r in rows:
    if r.get("maxbatch"):
        mb.append(f"{NAME[r['spec']]}\t{r['batch']}\t{r['first_fail']}\t{r['ms_per_token']:.2f}\t{r['tokens_per_s']:.1f}\t{r['hbm_after_load_GiB']:.2f}")
open(os.path.join(outd, "p3_1_maxbatch.tsv"), "w").write("\n".join(mb) + "\n"); print(); print("\n".join(mb))
if len(sys.argv) > 3:
    r46 = [json.loads(l) for l in open(sys.argv[3])]
    rot = ["batch\trep\tno_rotation_ms\trotation_ms\tratio"]
    for B in (1, 8):
        ratios = []
        for rep in range(3):
            a = [r["ms_per_token"] for r in r46 if r.get("part") == "P3-4" and r.get("spec") == "k128" and r.get("rep") == rep and r.get("batch") == B]
            b = [r["ms_per_token"] for r in r46 if r.get("part") == "P3-4" and r.get("spec") == "k128+had" and r.get("rep") == rep and r.get("batch") == B]
            if a and b:
                ratios.append(b[0] / a[0]); rot.append(f"{B}\t{rep}\t{a[0]:.3f}\t{b[0]:.3f}\t{b[0] / a[0]:.4f}")
        if ratios:
            rot.append(f"{B}\tmedian\t\t\t{st.median(ratios):.4f}")
    open(os.path.join(outd, "p3_4_rotation.tsv"), "w").write("\n".join(rot) + "\n"); print(); print("\n".join(rot))
    eq = [r for r in r46 if r.get("part") == "P3-4" and r.get("ctx") == 8192 and "error" not in r]
    if eq:
        i8k = [r for r in rows if r.get("maxbatch") and r["spec"] == "int8pc"][0]
        e = eq[-1]
        line = (f"int4 g128 asym (kernel) at int8's max 8k batch\t{e['batch']}\t\t{e['ms_per_token']:.2f}\t{e['tokens_per_s']:.1f}"
                f"\t(vs int8 at the same batch: {i8k['ms_per_token'] / e['ms_per_token']:.2f}x)")
        open(os.path.join(outd, "p3_1_maxbatch.tsv"), "a").write(line + "\n"); print(line)
    p6 = ["pair\tkl_mean\tkl_p99\tgreedy_agreement\ttokens\tpassed"]
    last = {}
    for r in r46:
        if r.get("part") == "P3-6" and "error" not in r:
            last[r["pair"]] = r
    for r in last.values():
        if True:
            p6.append(f"{r['pair']}\t{r['kl_mean']:.6f}\t{r['kl_p99']:.5f}\t{r['agree']:.4f}\t{r['tokens']}\t{r.get('passed', '')}")
    open(os.path.join(outd, "p3_6.tsv"), "w").write("\n".join(p6) + "\n"); print(); print("\n".join(p6))
