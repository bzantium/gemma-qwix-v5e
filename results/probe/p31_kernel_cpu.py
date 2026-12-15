"""P31: correctness of q/w4kernel.py in Pallas interpret mode on CPU (tiny shapes)."""
import sys, json
sys.path.insert(0, ".")
import jax, jax.numpy as jnp, numpy as np
from q.w4kernel import quantize_asym, ref_matmul, prepare, w4_matmul
out = {}
for (M, K, N, tk, tn) in [(1, 512, 1024, 512, 1024), (8, 2048, 2048, 1024, 1024)]:
    kx, kw = jax.random.split(jax.random.key(0))
    x = jax.random.normal(kx, (M, K), jnp.bfloat16)
    w = jax.random.normal(kw, (K, N), jnp.float32) * 0.02
    q, s, z = quantize_asym(w)
    y0 = ref_matmul(x, q, s, z)
    for carrier in ("i32n", "u4"):
        try:
            wc, s2, zs = prepare(q, s, z, carrier, tn)
            y = w4_matmul(x, wc, s2, zs, carrier=carrier, tk=tk, tn=tn, interpret=True).astype(jnp.float32)
            rel = float(jnp.linalg.norm(y - y0) / jnp.linalg.norm(y0))
        except Exception as e:
            rel = f"error: {type(e).__name__}: {str(e)[:200]}"
        out[f"{carrier} M{M} K{K} N{N}"] = rel; print(carrier, M, K, N, rel, flush=True)
json.dump(out, open("results/probe/p31_kernel_cpu.json", "w"), indent=1)
