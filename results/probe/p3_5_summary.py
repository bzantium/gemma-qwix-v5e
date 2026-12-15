"""P3-5 / P3-7: per-shape table from the final 3-process run (results/probe/p3_5/p3_5.jsonl; written as runs/p3_5/p3_2.jsonl on the runtime): median over the
3 processes of each row's ms per weight (each itself a median of 3 x 20 calls), spread = (max - min)
/ median across processes, and per-token sums over the 48 layers, raw and minus the scan floor."""
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1]) if '"ms"' in l]
NAME = lambda v: {"128": "kernel int4 g128 asym", "0": "kernel int4 per channel", "32": "kernel int4 g32 sym"}.get(v.split(":")[0], v)
by = collections.defaultdict(list)
for r in rows:
    by[(r["shape"], r["M"], NAME(r["variant"]))].append(r["ms"])
med = lambda v: sorted(v)[len(v) // 2]
T = {k: (med(v), (max(v) - min(v)) / med(v), len(v)) for k, v in by.items()}
paths = ["bf16", "int8pc", "int4pc", "g128x", "kernel int4 g128 asym", "kernel int4 per channel", "kernel int4 g32 sym", "had", "noop"]
shapes = ["q_kv", "q_global", "k_global", "o", "o_global", "gate_up", "down"]
print("shape\tM\t" + "\t".join(paths))
for s in shapes:
    for M in (1, 8):
        print(f"{s}\t{M}\t" + "\t".join(f"{T[(s, M, p)][0]:.4f} ({100 * T[(s, M, p)][1]:.0f}%)" if (s, M, p) in T else "-" for p in paths))
L = {"sliding": ["q_kv", "q_kv", "o", "gate_up", "gate_up", "down"], "global": ["q_global", "k_global", "o_global", "gate_up", "gate_up", "down"]}
had_inputs = {"sliding": ["q_kv", "o", "gate_up", "down"], "global": ["q_global", "o_global", "gate_up", "down"]}  # 4 rotated inputs per layer (q/kv share one, gate/up share one)
out = {}
for M in (1, 8):
    for p in paths[:7]:
        for fl in (0, 1):
            try:
                t = sum(n * sum(T[(s, M, p)][0] - fl * T[(s, M, "noop")][0] for s in L[g]) for g, n in (("sliding", 40), ("global", 8)))
            except KeyError:
                continue
            out[f"M{M} {p}{' minus floor' if fl else ''}"] = round(t, 2)
    try:
        out[f"M{M} rotation (4 inputs per layer, minus floor)"] = round(sum(n * sum(T[(s, M, "had")][0] - T[(s, M, "noop")][0] for s in had_inputs[g]) for g, n in (("sliding", 40), ("global", 8))), 2)
    except KeyError:
        pass
print(json.dumps(out, indent=1))
