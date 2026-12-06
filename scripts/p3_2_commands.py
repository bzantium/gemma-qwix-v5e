"""Print the P3-2 kernel-step run lines from the committed rows: one `p3_2_kernel.py` call per
(step, shape) with the variants that step timed on that shape (labels and variant strings are
stored in every row of results/probe/p3_2/p3_2.jsonl).

  python scripts/p3_2_commands.py results/probe/p3_2/p3_2.jsonl > runs/p3_2_run.sh   # then run it on the runtime
"""
import collections, json, sys

rows = [json.loads(l) for l in open(sys.argv[1])]
order, groups = [], collections.defaultdict(list)
for r in rows:
    k = (r["step"], r["shape"])
    if k not in groups:
        order.append(k)
    if r["variant"] not in groups[k]:
        groups[k].append(r["variant"])
print("set -e")
for step, shape in order:
    print(f"venv/bin/python results/probe/p3_2_kernel.py runs/p3_2 {step} {','.join(groups[(step, shape)])} {shape}")
