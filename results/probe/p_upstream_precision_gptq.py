# Driver run on the runtime after p_upstream_precision.py stopped at d=16384 (HBM OOM in the
# Cholesky stage): eager qwix GPTQ at d=2048 under a 360 s deadline. Run from this folder with the
# qwix fork branch (fix-gptq-bf16 a80d3ff) on PYTHONPATH.
import json, sys, time
sys.argv = ["x", "/content/qwixprec/p_upstream_precision_gptq.json"]
import jax, jax.numpy as jnp
import p_upstream_precision as P
P.T0 = time.time(); P.GPTQ_DEADLINE_S = 360
recs = []
plan = [("gemma_rot", jnp.bfloat16), ("gemma_rot", jnp.float32), ("gemma", jnp.float32), ("gauss", jnp.float32)]
for i, (kind, dt) in enumerate(plan):
    t = time.time()
    rec = P.run_case(kind, 2048, dt, True, 256, jax.random.key(200 + i))
    rec["case_s"] = round(time.time() - t, 1)
    recs.append(rec); print(json.dumps(rec), flush=True)
    json.dump(dict(meta=dict(jax=jax.__version__, devices=str(jax.devices())), cases=recs), open(sys.argv[1], "w"), indent=1)
