"""Summarize P32 v2 (results/probe/p32/p32_v2.jsonl): best ms per shape and path, and the per-token
sum over Gemma 4 12B's 48 layers (40 sliding: q, kv, o, gate, up, down; 8 global: q, k, o, gate,
up, down). Raw scan times, per-op floor (noop) included, as measured."""
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results/probe/p32/p32_v2.jsonl")]
best = collections.defaultdict(dict)
def put(k, path, ms):
    if ms < best[k].get(path, 1e9): best[k][path] = ms
for r in rows:
    if "ms" not in r: continue
    k, v = (r["shape"], r["M"]), r["variant"]
    if v in ("bf16", "int8_pc", "int4_pc", "noop", "hadamard_only"): put(k, v, r["ms"])
    elif v.startswith("int4a_g128") and "had" not in v:
        put(k, "xla_g128_unpadded", r["ms"]) if "pad8" not in v else None
        put(k, "xla_g128_best", r["ms"])
    elif v.startswith("pallas"): put(k, "kernel_v0", r["ms"])
paths = ["bf16", "int8_pc", "int4_pc", "xla_g128_unpadded", "xla_g128_best", "kernel_v0", "hadamard_only", "noop"]
print("shape M " + " ".join(paths))
for k in sorted(best): print(k[0], k[1], " ".join(f"{best[k].get(p, float('nan')):.4f}" for p in paths))
layer = {"sliding": ["q_kv", "q_kv", "o", "gate_up", "gate_up", "down"], "global": ["q_global", "k_global", "o_global", "gate_up", "gate_up", "down"]}
out = {}
for M in (1, 8):
    for p in paths[:6]:
        try:
            tot = 40 * sum(best[(s, M)][p] for s in layer["sliding"]) + 8 * sum(best[(s, M)][p] for s in layer["global"])
        except KeyError:
            tot = None
        out[f"M{M} {p}"] = tot
print(json.dumps({k: (round(v, 2) if v else None) for k, v in out.items()}, indent=1))
