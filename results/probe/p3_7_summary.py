"""P3-7: scan vs unrolled harness. Per-token sums over the 48 layers (40 sliding + 8 global, the
layer mix of p3_5_summary.py) of each path's ms per weight, per harness and batch, and the
int8 / kernel ratio."""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if '"ms"' in l]
T = {(r["harness"], r["M"], r["path"], r["shape"]): r["ms"] for r in rows}
L = {"sliding": ["q_kv", "q_kv", "o", "gate_up", "gate_up", "down"], "global": ["q_global", "k_global", "o_global", "gate_up", "gate_up", "down"]}
tot = lambda h, M, p: sum(n * sum(T[(h, M, p, s)] for s in L[g]) for g, n in (("sliding", 40), ("global", 8)))
print("harness\tM\tbf16\tint8pc\tkernel g128\tint8/kernel")
for h in ("scan", "unrolled"):
    for M in (1, 8):
        try:
            b, i, k = (tot(h, M, p) for p in ("bf16", "int8pc", "kernel g128"))
        except KeyError:
            continue
        print(f"{h}\t{M}\t{b:.2f}\t{i:.2f}\t{k:.2f}\t{i / k:.3f}")
