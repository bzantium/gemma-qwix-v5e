"""P34: correctness of the generalized kernel (q/w4kernel.py w4mm) in Pallas interpret mode on CPU."""
import sys, json, itertools
sys.path.insert(0, ".")
import jax, jax.numpy as jnp
from q.w4kernel import quantize, ref, prepare2, w4mm
out = {}
for (M, K, N, tk, tn), b, sym, conv in itertools.product(
        [(1, 512, 512, 512, 512), (8, 2048, 1024, 1024, 512)], (128, 32, 0), (False, True), ("f32", "magic")):
    kx, kw = jax.random.split(jax.random.key(0))
    x = jax.random.normal(kx, (M, K), jnp.bfloat16)
    w = jax.random.normal(kw, (K, N), jnp.float32) * 0.02
    q, s, z = quantize(w, b, sym)
    y0 = ref(x, q, s, z, b)
    key = f"M{M} K{K} N{N} b{b} {'sym' if sym else 'asym'} {conv}"
    try:
        wc, s2, zs = prepare2(q, s, z, b, conv, tk, tn)
        y = w4mm(x, wc, s2, zs, b=b, conv=conv, tk=tk, tn=tn, interpret=True).astype(jnp.float32)
        out[key] = float(jnp.linalg.norm(y - y0) / jnp.linalg.norm(y0))
    except Exception as e:
        out[key] = f"error: {type(e).__name__}: {str(e)[:300]}"
    print(key, out[key], flush=True)
json.dump(out, open("results/probe/p34_kernel2_cpu.json", "w"), indent=1)
