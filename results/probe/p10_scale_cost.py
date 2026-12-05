"""P1-E5: cost of per-block scales in a bandwidth-bound decode matmul on TPU v5e, XLA level.

M=8 activations scan over L=8 distinct 8192x8192 int4 weights (as P7). Each weight carries one scale
per block of b rows (contraction axis) and output column, applied inside the jit before the dot:
  bf16 scale:   w_bf16 * s                         (a multiply per element)
  pow2 mul:     w_bf16 * exp2(e)    e int8         (same multiply, 1-byte scale)
  pow2 bits:    bitcast(w_bf16) + (e << 7)         (an integer add to the exponent field: shift-only)
  none:         per-channel int4 (scale applied to the output), the T0a baseline
This is what XLA fuses for these expressions on v5e, not a hand-written kernel; it says whether the
scale arithmetic or the scale bytes show up in decode time, not what a dedicated unit would cost.
"""
import json, os, sys, time
import numpy as np, jax, jax.numpy as jnp
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs/p10"; os.makedirs(OUT, exist_ok=True)
L, M, K, N = 8, 8, 8192, 8192
k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
x = jax.random.normal(k1, (M, K), jnp.bfloat16)
w4 = jnp.clip(jnp.round(jax.random.normal(k2, (L, K, N)) * 3), -7, 7).astype(jnp.int4)
bf_w = jax.random.normal(k2, (L, K, N), jnp.bfloat16)
res = dict(jax=jax.__version__, device=str(jax.devices()[0]), kind=jax.devices()[0].device_kind, rows={})

def bench(name, f, args, wbytes):
    jf = jax.jit(lambda *a: jax.lax.scan(lambda c, w: (c, f(x, *w)), None, a)[1])
    comp = jf.lower(*args).compile()
    for _ in range(3): jax.block_until_ready(jf(*args))
    runs = []  # 3 runs of 20 calls; each run's median, then the median of the runs
    for _ in range(3):
        ts = []
        for _ in range(20):
            t0 = time.perf_counter(); jax.block_until_ready(jf(*args)); ts.append(time.perf_counter() - t0)
        runs.append(float(np.median(ts)) * 1e3 / L)
    ms = float(np.median(runs))
    r = dict(ms_per_weight=ms, ms_runs=runs, ms_min_call=float(np.min(ts)) * 1e3 / L, weight_plus_scale_gbps=wbytes / ms / 1e6, n_fusion=comp.as_text().count("fusion("))
    res["rows"][name] = r; print(name, r, flush=True)

bench("bf16", lambda x, w: x @ w, (bf_w,), K * N * 2)
del bf_w
bench("int4_perchannel", lambda x, w, s: (x @ w.astype(jnp.bfloat16)) * s, (w4, jnp.ones((L, 1, N), jnp.bfloat16)), K * N / 2 + N * 2)
for b in (32, 128):
    sb = jax.random.uniform(k3, (L, K // b, 1, N), minval=0.5, maxval=2).astype(jnp.bfloat16)
    e8 = jnp.round(jnp.log2(sb.astype(jnp.float32))).astype(jnp.int8)
    def deq_bf16(w, s, b=b):
        return (w.astype(jnp.bfloat16).reshape(K // b, b, N) * s).reshape(K, N)
    def deq_pow2_mul(w, e, b=b):
        return (w.astype(jnp.bfloat16).reshape(K // b, b, N) * jnp.exp2(e.astype(jnp.bfloat16))).reshape(K, N)
    def deq_pow2_bits(w, e, b=b):
        wb = w.astype(jnp.bfloat16).reshape(K // b, b, N)
        bits = jax.lax.bitcast_convert_type(wb, jnp.int16) + (e.astype(jnp.int16) << 7)
        return jnp.where(wb == 0, wb, jax.lax.bitcast_convert_type(bits, jnp.bfloat16)).reshape(K, N)
    nblk = K // b * N
    # scale after a per-block batched dot: the int4 weight feeds the dot directly (as per-channel),
    # partial sums (M, K/b, N) are scaled and reduced; the scale multiply moves off the weights
    def blockdot(x, w, s, b=b, pow2=False):
        xb = x.reshape(M, K // b, b)
        wb = w.reshape(K // b, b, N)
        part = jnp.einsum("mkb,kbn->mkn", xb, wb.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        sc = jnp.exp2(s.astype(jnp.float32))[:, 0] if pow2 else s.astype(jnp.float32)[:, 0]
        return (part * sc[None]).sum(1).astype(jnp.bfloat16)
    bench(f"int4_b{b}_bf16scale", lambda x, w, s, f=deq_bf16: x @ f(w, s), (w4, sb), K * N / 2 + nblk * 2)
    bench(f"int4_b{b}_pow2mul", lambda x, w, e, f=deq_pow2_mul: x @ f(w, e), (w4, e8), K * N / 2 + nblk)
    bench(f"int4_b{b}_pow2bits", lambda x, w, e, f=deq_pow2_bits: x @ f(w, e), (w4, e8), K * N / 2 + nblk)
    bench(f"int4_b{b}_blockdot_bf16scale", lambda x, w, s, f=blockdot: f(x, w, s), (w4, sb), K * N / 2 + nblk * 2)
    bench(f"int4_b{b}_blockdot_pow2", lambda x, w, e, f=blockdot: f(x, w, e, pow2=True), (w4, e8), K * N / 2 + nblk)
    # control (review round 2, F3): the same exponent stored in 2 bytes, so bytes match the bf16 scale
    bench(f"int4_b{b}_blockdot_pow2_2byte", lambda x, w, e, f=blockdot: f(x, w, e, pow2=True), (w4, e8.astype(jnp.int16)), K * N / 2 + nblk * 2)
    ref_y = x @ deq_bf16(w4[0], sb[0]); bd_y = blockdot(x, w4[0], sb[0])
    res["rows"][f"int4_b{b}_blockdot_bf16scale"]["rel_err_vs_dequant"] = float(jnp.linalg.norm((ref_y - bd_y).astype(jnp.float32)) / jnp.linalg.norm(ref_y.astype(jnp.float32)))
    # correctness of the bit trick against the multiply
    d1 = deq_pow2_mul(w4[0], e8[0]); d2 = deq_pow2_bits(w4[0], e8[0])
    res["rows"][f"int4_b{b}_pow2bits"]["max_abs_diff_vs_mul"] = float(jnp.max(jnp.abs(d1.astype(jnp.float32) - d2.astype(jnp.float32))))
json.dump(res, open(f"{OUT}/p10.json", "w"), indent=1); print("done")
