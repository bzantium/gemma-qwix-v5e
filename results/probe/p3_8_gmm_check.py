"""P3-8 correctness: tokamax gmm_v2 (as tpu-inference PR #4056 calls it) against XLA int4 g128 on
Gemma 4 12B's linear shapes, random weights, batch 1 and 8.

  python results/probe/p3_8_gmm_check.py OUT

Per (K, N, batch): relative L2 error against the f32 reference of the same codes for
  g128x  XLA int4 g128 asym (q/decode.py)
  gmmz   gmm_v2 on the same asym codes plus the zero-point term
  k128   the Pallas kernel (w4mm)
  gmm    gmm_v2 on symmetric g128 codes (its own reference)
and gmmz vs g128x directly. One JSON line per row in OUT/p3_8_check.jsonl.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import jax, jax.numpy as jnp
from q import decode as dq
from q.w4kernel import quantize, ref

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
f = open(os.path.join(OUT, "p3_8_check.jsonl"), "a")


def rel(a, b):
    a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


key = jax.random.PRNGKey(0)
for (K, N) in dq.XLA_BEST:
    key, k1, k2 = jax.random.split(key, 3)
    w = (jax.random.normal(k1, (K, N), jnp.float32) * 0.02)
    qa, sa, za = quantize(w, 128, False)
    qs, ss, zs = quantize(w, 128, True)
    qw = {k: dq.make_qw(w, "gate_proj", k) for k in ("g128x", "gmmz", "k128", "gmm")}
    for M in (1, 8):
        x = jax.random.normal(jax.random.fold_in(k2, M), (M, K), jnp.float32).astype(jnp.bfloat16)
        ra, rs = ref(x, qa, sa, za, 128), ref(x, qs, ss, zs, 128)
        y = {k: jax.jit(dq.qmatmul)(v, x) for k, v in qw.items()}
        r = dict(K=K, N=N, batch=M, jax=jax.__version__,
                 relerr_vs_ref={k: rel(y[k], rs if k == "gmm" else ra) for k in y},
                 gmmz_vs_g128x=rel(y["gmmz"], y["g128x"]),
                 bytes={k: v.nbytes for k, v in qw.items()})
        f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)
print("done", flush=True)
