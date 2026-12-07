"""Correctness and timing: wna16_matmul vs gmm_v2 (#4056 path) vs XLA fallback.

Run with PYTHONPATH pointing at the overlay that has the wna16_matmul kernel.
Writes one JSON line per (shape, M, method) to argv[1].
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from tpu_inference.kernels.wna16_matmul import kernel as wk
from tpu_inference.layers.common.linear import (_safe_calculate_tiling, gmm_v2,
                                                xla_quantized_matmul)

OUT = open(sys.argv[1], "a")
G = 128
REPS = 32
# (name, K, N): Qwen3-4B linears (q, kv, o, gate_up, down) and Gemma-4-12B-like.
ALL_SHAPES = [
    ("q_proj", 2560, 4096),
    ("kv_proj", 2560, 1024),
    ("o_proj", 4096, 2560),
    ("gate_up", 2560, 19456),
    ("down", 9728, 2560),
    ("g12b_up", 3840, 15360),
    ("g12b_down", 15360, 3840),
]
import os
_only = os.environ.get("BENCH_SHAPES")
SHAPES = [s for s in ALL_SHAPES if not _only or s[0] in _only.split(",")]
MS = [int(m) for m in os.environ.get("BENCH_MS", "1,8,32,128,512").split(",")]
EXTRA_TILES = {
    "down": [(4864, 512)],
    "g12b_down": [(3840, 1280)],
    "g12b_up": [(3840, 512)],
    "o_proj": [(4096, 512), (4096, 256), (1024, 1280)],
}


def timed(fn, xs):
    """Mean seconds per call over REPS distinct inputs inside one dispatch."""
    f = jax.jit(lambda xs: jax.lax.map(fn, xs))
    f(xs).block_until_ready()
    best = 1e9
    for _ in range(5):
        t = time.perf_counter()
        f(xs).block_until_ready()
        best = min(best, time.perf_counter() - t)
    return best / REPS


def rel(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def emit(**kw):
    print(json.dumps(kw), flush=True)
    OUT.write(json.dumps(kw) + "\n")
    OUT.flush()


def main():
    print(jax.devices(), flush=True)
    for name, K, N in SHAPES:
        rng = np.random.default_rng(0)
        codes = rng.integers(-8, 8, size=(K, N), dtype=np.int8)
        scale = jnp.asarray(rng.uniform(0.5, 1.5, (K // G, N)) / 64,
                            jnp.bfloat16)
        w_int4 = jnp.asarray(codes).astype(jnp.int4)
        w_f32 = (codes.astype(np.float32).reshape(K // G, G, N) *
                 np.asarray(scale, np.float32)[:, None]).reshape(K, N)
        w_f32 = jnp.asarray(w_f32)
        wbytes = K * N / 2 + scale.size * 2
        tiles = [wk.get_tile_sizes(K, N, G)]
        if not os.environ.get("BENCH_DEFAULT_TILES"):
            tiles += EXTRA_TILES.get(name, [])
        packed = {}
        for tk, tn in tiles:
            if K % tk or N % tn or (tk // 2) % G:
                continue
            packed[(tk, tn)] = (jnp.asarray(wk.pack_weight(codes, tk, tn)),
                                wk.pack_scale(scale, tk, G))
        s3 = scale[:, None, :]
        for M in MS:
            xs = jax.random.normal(jax.random.key(M), (REPS, M, K),
                                   jnp.bfloat16)
            ref = jnp.dot(xs[0].astype(jnp.float32),
                          w_f32,
                          precision="highest")
            methods = {}
            for (tk, tn), (wp, sp) in packed.items():
                methods[f"wna16_matmul[{tk}x{tn}]"] = (
                    lambda x, wp=wp, sp=sp, tk=tk, tn=tn: wk.wna16_matmul(
                        x, wp, sp, group_size=G, tk=tk, tn=tn))

            def gmm(x):
                return gmm_v2(lhs=x,
                              rhs=w_int4[None],
                              group_sizes=jnp.array([x.shape[0]], jnp.int32),
                              rhs_scale=s3[None],
                              rhs_bias=None,
                              group_offset=jnp.array([0], jnp.int32),
                              tile_info=_safe_calculate_tiling,
                              zero_initialize=False,
                              preferred_element_type=x.dtype,
                              maybe_quantize_lhs=False)

            methods["gmm_v2"] = gmm
            if not os.environ.get("BENCH_SKIP_XLA"):
              methods["xla_quantized_matmul"] = (
                  lambda x: xla_quantized_matmul(
                      x, w_int4, scale, quantize_activation=False))
            for mname, fn in methods.items():
                try:
                    y = jax.jit(fn)(xs[0])
                    err = rel(y, ref)
                    t = timed(fn, xs)
                    emit(shape=name, K=K, N=N, M=M, method=mname,
                         rel_err=err, us=t * 1e6,
                         gbps=wbytes / t / 1e9)
                except Exception as e:  # pylint: disable=broad-except
                    emit(shape=name, K=K, N=N, M=M, method=mname,
                         error=repr(e)[:400])


if __name__ == "__main__":
    main()
