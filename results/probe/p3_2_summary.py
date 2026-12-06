"""P3-2 running chart data: per step, the best kernel row per (shape, M) and the per-token sum over
Gemma 4 12B's 48 layers (40 sliding: q, kv, o, gate, up, down; 8 global: q, k, o, gate, up, down),
raw and with the scan's per-op floor (noop, same process) subtracted, against int8 per channel.
Each step is the best over all steps up to it (a step keeps what earlier steps found).
Stop rule (plan P3-2, P8-11) reads the raw ratio: int8 sum / kernel sum >= 1.4."""
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1]) if '"ms"' in l]
LAYER = {"sliding": ["q_kv", "q_kv", "o", "gate_up", "gate_up", "down"],
         "global": ["q_global", "k_global", "o_global", "gate_up", "gate_up", "down"]}
steps = list(dict.fromkeys(r["step"] for r in rows))
base = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r["variant"] in ("noop", "bf16", "int8pc", "int4pc", "had"):
        base[r["variant"]][(r["shape"], r["M"])].append(r["ms"])
med = lambda v: sorted(v)[len(v) // 2]
B = {p: {k: med(v) for k, v in d.items()} for p, d in base.items()}
def tot(d, M, floor=0.0):
    try:
        return 40 * sum(d[(s, M)] - floor * B["noop"][(s, M)] for s in LAYER["sliding"]) + \
               8 * sum(d[(s, M)] - floor * B["noop"][(s, M)] for s in LAYER["global"])
    except KeyError:
        return None
best, cfg = {}, {}
out = {"baselines": {f"M{M} {p}": [round(tot(B[p], M) or -1, 2), round(tot(B[p], M, 1) or -1, 2)]
                     for M in (1, 8) for p in ("bf16", "int8pc", "int4pc") if p in B}, "steps": []}
for st in steps:
    for r in rows:
        if r["step"] == st and "b" in r and r.get("b") == 128 and (r.get("rel_err") or 1) < 0.01:
            k = (r["shape"], r["M"])
            if r["ms"] < best.get(k, 1e9):
                best[k] = r["ms"]; cfg[k] = r["variant"]
    s = {"step": st}
    for M in (1, 8):
        t, tf = tot(best, M), tot(best, M, 1)
        i8, i8f = tot(B["int8pc"], M), tot(B["int8pc"], M, 1)
        s[f"M{M}"] = dict(ms=t and round(t, 2), ms_minus_floor=tf and round(tf, 2),
                          int8_over_kernel=t and round(i8 / t, 3), int8_over_kernel_minus_floor=tf and round(i8f / tf, 3))
    s["config"] = {f"{k[0]} M{k[1]}": v for k, v in sorted(cfg.items())}
    out["steps"].append(s)
print(json.dumps(out, indent=1))
