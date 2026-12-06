# Compile-only memory analysis of q.gptq_awq pieces for one (K, N) shape, on whatever device JAX has.
#   python scripts/mem_gptq.py K N FORMAT
import sys, functools, jax, jax.numpy as jnp
sys.path.insert(0, ".")
from q import gptq_awq as G
K, N = int(sys.argv[1]), int(sys.argv[2]); fmt = sys.argv[3]
W = jax.ShapeDtypeStruct((K, N), jnp.float32); H = jax.ShapeDtypeStruct((K, K), jnp.float32)
def rep(name, f, *a):
    m = jax.jit(f).lower(*a).compile().memory_analysis()
    print(f"{name:14s} K={K} N={N} {fmt} temp GB {m.temp_size_in_bytes / 2**30:.3f}", flush=True)
rep("hinv", lambda h: G._hinv_upper(h, 0.01), H)
rep("gptq_noclip", lambda w, h: G.gptq(w, h, fmt, clip_search=False), W, H)
rep("gptq", lambda w, h: G.gptq(w, h, fmt), W, H)
