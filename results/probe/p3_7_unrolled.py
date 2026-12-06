"""P3-7 check of the scan harness: the same per-shape timings with L distinct weights passed as
separate arrays and the L calls unrolled in one jit (no stacked weights, so no dynamic slice in front
of the Pallas call), each call its own activation; compared with the scan rows of the same process.

  python results/probe/p3_7_unrolled.py OUT [SHAPES]
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, jax, jax.numpy as jnp
from q.w4kernel import quantize, prepare2, w4mm
from q.decode import pick_tiles

OUT = sys.argv[1]; ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
os.makedirs(OUT, exist_ok=True)
f = open(f"{OUT}/p3_7.jsonl", "a")
SHAPES = {"q_kv": (3840, 4096), "q_global": (3840, 8192), "gate_up": (3840, 15360), "o": (4096, 3840),
          "o_global": (8192, 3840), "down": (15360, 3840), "k_global": (3840, 512)}
L = 8


def bench(fn, ws, X, harness):
    if harness == "scan":
        st = [jnp.stack(a) for a in zip(*ws)]
        jf = jax.jit(lambda X, *st: jax.lax.scan(lambda c, a: (c, fn(a[0], *a[1:])), None, (X, *st))[1])
        args = (X, *st)
    else:
        jf = jax.jit(lambda X, ws: [fn(X[i], *ws[i]) for i in range(L)])
        args = (X, ws)
    jax.block_until_ready(jf(*args))
    for _ in range(2): jax.block_until_ready(jf(*args))
    runs = []
    for _ in range(3):
        ts = []
        for _ in range(20):
            t0 = time.perf_counter(); jax.block_until_ready(jf(*args)); ts.append(time.perf_counter() - t0)
        runs.append(float(np.median(ts)) * 1e3 / L)
    return float(np.median(runs)), runs


for name, (K, N) in SHAPES.items():
    if ONLY and name not in ONLY: continue
    wf = jax.random.normal(jax.random.key(1), (L, K, N), jnp.float32) * 0.02
    tk, tn = pick_tiles(K, N, 128, "magic")
    kern = [prepare2(*quantize(wf[i], 128, False), 128, "magic", tk, tn, s3=True, z8=True) for i in range(L)]
    s8 = [jnp.max(jnp.abs(wf[i]), 0, keepdims=True) / 127 for i in range(L)]
    i8 = [(jnp.round(wf[i] / s8[i]).astype(jnp.int8), s8[i].astype(jnp.bfloat16)) for i in range(L)]
    b16 = [(wf[i].astype(jnp.bfloat16),) for i in range(L)]
    del wf
    for M in (1, 8):
        X = jax.random.normal(jax.random.key(2), (L, M, K), jnp.bfloat16)
        for path, ws, fn in (("bf16", b16, lambda x, w: x @ w),
                             ("int8pc", i8, lambda x, w, s: ((x @ w.astype(jnp.bfloat16)) * s).astype(jnp.bfloat16)),
                             ("kernel g128", kern, lambda x, w, s, z: w4mm(x, w, s, z, b=128, conv="magic", tk=tk, tn=tn)),
                             ("noop", [(jnp.zeros((1,), jnp.bfloat16),)] * L, lambda x, z: x[:, :1] + z)):
            for h in ("scan", "unrolled"):
                try:
                    ms, runs = bench(fn, ws, X, h)
                    r = dict(shape=name, K=K, N=N, M=M, path=path, harness=h, ms=ms, runs=runs, tk=tk, tn=tn)
                except Exception as e:
                    r = dict(shape=name, M=M, path=path, harness=h, error=f"{type(e).__name__}: {str(e)[:300]}")
                f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)
