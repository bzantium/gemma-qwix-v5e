"""P7 (first TPU job, ~0.3 h): what TPU v5e actually does with each low-precision format.

1. HBM bytes really allocated per element (memory_stats delta) for bf16, int8, int4, uint4,
   float8_e4m3fn, float8_e5m2, float8_e4m3b11fnuz, float4_e2m1fn (if JAX has it).
2. Matmul throughput (M=N=K=8192 compute-bound, and M=8 x 8192 x 8192 bandwidth-bound decode
   shape) for: bf16 x bf16; int8 x int8 -> int32; bf16 act x int8 weight (convert in jit);
   bf16 act x int4 weight; bf16 x fp8 weight; fp8 x fp8 (preferred_element_type f32);
   qwix weight-only int8/int4 einsum path; qwix w8a8.
3. The compiled HLO of each (saved), to see whether a convert to bf16 sits before the dot and
   whether the dot keeps an s8/s4/f8 operand.
Each case: 3 warm-ups, median of 20 synced calls, TFLOP/s and effective GB/s of weight reads.
A case that fails to compile is kept as data.
  python p7_v5e_dtype_matrix.py /content/q/runs/p7
"""
import json, os, sys, time, traceback
import jax, jax.numpy as jnp, numpy as np
import qwix

OUT = sys.argv[1] if len(sys.argv) > 1 else "p7"
os.makedirs(OUT, exist_ok=True)
dev = jax.devices()[0]
used = lambda: (dev.memory_stats() or {}).get("bytes_in_use", 0)
res = dict(meta=dict(jax=jax.__version__, qwix=qwix.__version__, device=str(dev),
                     kind=getattr(dev, "device_kind", "")), alloc={}, matmul={})

DTYPES = ["bfloat16", "int8", "int4", "uint4", "float8_e4m3fn", "float8_e5m2", "float8_e4m3b11fnuz", "float4_e2m1fn"]
N = int(os.environ.get("P7_N", 8192))
for name in DTYPES:
    try:
        dt = jnp.dtype(name)
        b0 = used()
        x = jax.device_put(jnp.zeros((N, N), dtype=dt), dev); x.block_until_ready()
        res["alloc"][name] = dict(hbm_bytes_per_elem=(used() - b0) / (N * N), itemsize=dt.itemsize)
        del x
    except Exception as e:
        res["alloc"][name] = dict(error=f"{type(e).__name__}: {e}"[:300])
    print("alloc", name, res["alloc"][name], flush=True)

import re
def dot_ops(txt):
    """For every dot/convolution instruction in the optimized HLO: its result and operand types."""
    out = []
    shapes = {}
    for line in txt.splitlines():
        m = re.match(r"\s*(?:ROOT )?%?([\w.\-]+) = (\w+)\[", line)
        if m:
            shapes[m.group(1)] = m.group(2)
    for line in txt.splitlines():
        if re.search(r"= \w+\[[^\]]*\][^ ]* (dot|convolution)\(", line):
            res_t = re.search(r"= (\w+)\[", line).group(1)
            args = re.search(r"(?:dot|convolution)\(([^)]*)\)", line).group(1)
            ops = []
            for a in args.split(","):
                a = a.strip()
                t = re.match(r"(\w+)\[", a)
                ops.append(t.group(1) if t else shapes.get(a.lstrip("%"), "?"))
            out.append(f"{res_t}<-{'x'.join(ops)}")
    return sorted(set(out))

def bench(name, fn, args, flops, wbytes):
    try:
        jf = jax.jit(fn)
        comp = jf.lower(*args).compile()
        txt = comp.as_text()
        try:
            ma = comp.memory_analysis(); arg_bytes = int(ma.argument_size_in_bytes); tmp_bytes = int(ma.temp_size_in_bytes)
        except Exception:
            arg_bytes = tmp_bytes = -1
        open(f"{OUT}/{name}.hlo.txt", "w").write(txt)
        for _ in range(3): jax.block_until_ready(jf(*args))
        ts = []
        for _ in range(20):
            t0 = time.perf_counter(); jax.block_until_ready(jf(*args)); ts.append(time.perf_counter() - t0)
        ms = float(np.median(ts)) * 1e3
        r = dict(arg_bytes=arg_bytes, temp_bytes=tmp_bytes, ms=ms, ms_min=float(np.min(ts)) * 1e3, tflops=flops / ms / 1e9, weight_gbps=wbytes / ms / 1e6,
                 dots=dot_ops(txt), n_convert=txt.count(" convert("))
    except Exception as e:
        r = dict(error=f"{type(e).__name__}: {e}"[:500])
    res["matmul"][name] = r
    print("mm", name, r, flush=True)

ka, kw_ = jax.random.split(jax.random.key(0))
for M in [N, 8]:
    K = Nn = N
    flops = 2 * M * K * Nn
    a = jax.random.normal(ka, (M, K), jnp.bfloat16)
    w = jax.random.normal(kw_, (K, Nn), jnp.bfloat16)
    a8 = jnp.clip(a * 30, -127, 127).astype(jnp.int8); w8 = jnp.clip(w * 30, -127, 127).astype(jnp.int8)
    w4 = jnp.clip(w * 3, -8, 7).astype(jnp.int4)
    sfx = f"_M{M}"
    bench("bf16xbf16" + sfx, lambda x, y: x @ y, (a, w), flops, K * Nn * 2)
    bench("s8xs8_s32" + sfx, lambda x, y: jax.lax.dot(x, y, preferred_element_type=jnp.int32), (a8, w8), flops, K * Nn)
    bench("bf16xs8w" + sfx, lambda x, y: x @ y.astype(jnp.bfloat16), (a, w8), flops, K * Nn)
    bench("bf16xs8w_mixed" + sfx, lambda x, y: jax.lax.dot(x, y, preferred_element_type=jnp.float32), (a, w8), flops, K * Nn)
    a4 = jnp.clip(a * 3, -8, 7).astype(jnp.int4)
    bench("s4xs4_s32" + sfx, lambda x, y: jax.lax.dot(x, y, preferred_element_type=jnp.int32), (a4, w4), flops, K * Nn / 2)
    bench("bf16xs4w" + sfx, lambda x, y: x @ y.astype(jnp.bfloat16), (a, w4), flops, K * Nn / 2)
    for f8 in ["float8_e4m3fn", "float8_e5m2", "float8_e4m3b11fnuz"]:
        wf = w.astype(f8); af = a.astype(f8)
        bench(f"bf16x{f8}w" + sfx, lambda x, y: x @ y.astype(jnp.bfloat16), (a, wf), flops, K * Nn)
        bench(f"{f8}x{f8}" + sfx, lambda x, y: jax.lax.dot(x, y, preferred_element_type=jnp.float32), (af, wf), flops, K * Nn)
    for qt in ["int8", "int4"]:
        qw = qwix.quantize(w, qt, channelwise_axes=[1])
        bench(f"qwix_w_{qt}" + sfx, lambda x, q: qwix.dot_general(x, q, (((1,), (0,)), ((), ()))), (a, qw), flops, K * Nn * (1 if qt == "int8" else 0.5))
    qa = qwix.quantize(a, "int8", channelwise_axes=[0]); qw8 = qwix.quantize(w, "int8", channelwise_axes=[1])
    bench("qwix_w8a8" + sfx, lambda x, q: qwix.dot_general(x, q, (((1,), (0,)), ((), ()))), (qa, qw8), flops, K * Nn)
    # Decode shape without dispatch overhead: one jit scans M=8 activations over L distinct weights,
# so per-weight time ~ total / L (weights differ, so nothing stays in cache).
L = int(os.environ.get("P7_L", 8))
M = 8; K = Nn = N
flops = 2 * M * K * Nn
a = jax.random.normal(ka, (M, K), jnp.bfloat16)
ws = jax.random.normal(kw_, (L, K, Nn), jnp.bfloat16)
def scanned(f):
    return lambda x, wst: jax.lax.scan(lambda c, w: (c, f(x, w)), None, wst)[1]
cases = {
    "bf16xbf16": (lambda x, y: x @ y, ws, K * Nn * 2),
    "bf16xs8w": (lambda x, y: x @ y.astype(jnp.bfloat16), jnp.clip(ws * 30, -127, 127).astype(jnp.int8), K * Nn),
    "bf16xs4w": (lambda x, y: x @ y.astype(jnp.bfloat16), jnp.clip(ws * 3, -8, 7).astype(jnp.int4), K * Nn / 2),
    "bf16xf8e4m3fnw": (lambda x, y: x @ y.astype(jnp.bfloat16), ws.astype(jnp.float8_e4m3fn), K * Nn),
}
for qt in ["int8", "int4"]:
    try:
        cases[f"qwix_w_{qt}"] = (lambda x, q: qwix.dot_general(x, q, (((1,), (0,)), ((), ()))),
                                 qwix.quantize(ws, qt, channelwise_axes=[0, 2]), K * Nn * (1 if qt == "int8" else 0.5))
    except Exception as e:
        res["matmul"][f"scan_qwix_w_{qt}_M8"] = dict(error=f"{type(e).__name__}: {e}"[:300])
for nm, (f, wst, wb) in cases.items():
    bench(f"scan{L}_{nm}_M8", scanned(f), (a, wst), flops * L, wb * L)
del ws, cases
json.dump(res, open(f"{OUT}/p7.json", "w"), indent=1)
json.dump(res, open(f"{OUT}/p7.json", "w"), indent=1)
print("done")
