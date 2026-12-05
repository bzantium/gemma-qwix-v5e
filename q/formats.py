"""4-bit weight formats at matched bits per weight, as fake quantization (quantize, dequantize).

Each format is a qwix qtype plus a block (tile) along the contraction axis and a scale dtype, so
only the element format changes inside a matched group:
  4.25 bpw: int4 / nf4 / e2m1 with a bf16 scale per 64 weights; mxint4 / mxfp4 (block 32, E8M0)
  4.5 bpw:  int4 with a bf16 scale per 32 weights; nvfp4 (block 16, E4M3 scale)
  8 bpw+:   int8 per output channel (reference)
Every format gets the same per-block clip search (MSE over a fixed grid of clip ratios), and an
optional Hadamard rotation of the contraction axis (W -> H W, quantize, rotate back), which is
exact for weight-only simulation because x W = (x H^T)(H W) for orthonormal H.
"""
from __future__ import annotations
import dataclasses
import jax, jax.numpy as jnp
import qwix

@dataclasses.dataclass(frozen=True)
class Fmt:
    name: str
    qtype: object
    tile: int | None          # block along the contraction axis; None = per output channel
    scale_dtype: object = None  # None = qwix default for the qtype
    bpw: float = 4.25
    rotate: bool = False

FORMATS = {f.name: f for f in [
    Fmt("int8_pc", "int8", None, None, 8.0),
    Fmt("int4_t64", "int4", 64, jnp.bfloat16, 4.25),
    Fmt("nf4_t64", "nf4", 64, jnp.bfloat16, 4.25),
    Fmt("e2m1_t64", jnp.float4_e2m1fn, 64, jnp.bfloat16, 4.25),
    Fmt("mxint4", "mxint4", None, None, 4.25),
    Fmt("mxfp4", "mxfp4", None, None, 4.25),
    Fmt("int4_t32", "int4", 32, jnp.bfloat16, 4.5),  # qwix rejects an fp8 scale; bf16 per 32 = 4.5 bpw
    Fmt("nvfp4", "nvfp4", None, None, 4.5),
    Fmt("int4_t64_had", "int4", 64, jnp.bfloat16, 4.25, rotate=True),
]}
CLIPS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)

HAD_BLOCK = 256  # Gemma 4 12B dims (3840, 15360, 4096) are multiples of 256, not powers of two

def hadamard(n: int, dtype=jnp.float32) -> jax.Array:
    """Orthonormal Hadamard of size n if n is a power of two, else block-diagonal with
    HAD_BLOCK-sized Hadamard blocks (n must be a multiple of HAD_BLOCK)."""
    if n & (n - 1):
        assert n % HAD_BLOCK == 0, f"size {n} is neither a power of two nor a multiple of {HAD_BLOCK}"
        return jax.scipy.linalg.block_diag(*([hadamard(HAD_BLOCK, dtype)] * (n // HAD_BLOCK)))
    h = jnp.ones((1, 1), dtype)
    while h.shape[0] < n:
        h = jnp.block([[h, h], [h, -h]])
    return h / jnp.sqrt(jnp.asarray(n, dtype))

MX_BLOCK = {"mxint4": 32, "mxfp4": 32, "nvfp4": 16}

def block_of(f: Fmt) -> int | None:
    return f.tile or (MX_BLOCK.get(f.qtype) if isinstance(f.qtype, str) else None)

def _fq(w2: jax.Array, f: Fmt) -> jax.Array:
    """Fake-quantize a (K, N) matrix, contraction axis 0, no clip search."""
    b = block_of(f)
    qa = qwix.quantize(w2, f.qtype, channelwise_axes=[1], tiled_axes={0: b} if b else None,
                       scale_dtype=f.scale_dtype)
    return qwix.dequantize(qa).astype(jnp.float32)

def fake_quant(w: jax.Array, f: Fmt, contract_axis=0, clip_search: bool = True) -> jax.Array:
    """Fake-quantize w with format f along contract_axis (an int, or a tuple of adjacent axes that
    are merged into one contraction axis); returns float32 of w's shape."""
    if isinstance(contract_axis, tuple):
        a0, a1 = contract_axis
        assert a1 == a0 + 1
        shp0 = w.shape
        merged = w.reshape(shp0[:a0] + (shp0[a0] * shp0[a1],) + shp0[a1 + 1:])
        return fake_quant(merged, f, a0, clip_search).reshape(shp0)
    w32 = jnp.moveaxis(w.astype(jnp.float32), contract_axis, 0)
    shp = w32.shape
    w2 = w32.reshape(shp[0], -1)
    if f.rotate:
        h = hadamard(shp[0]); w2 = h @ w2
    block = block_of(f)
    if not clip_search or block is None:
        best = _fq(w2, f)
    else:
        K = w2.shape[0]
        wb = w2.reshape(K // block, block, -1)
        amax = jnp.max(jnp.abs(wb), axis=1, keepdims=True)
        best, best_err = None, None
        for c in CLIPS:
            wc = jnp.clip(wb, -c * amax, c * amax).reshape(K, -1)
            dq = _fq(wc, f)
            err = jnp.sum((dq.reshape(wb.shape) - wb) ** 2, axis=1, keepdims=True)
            if best is None:
                best, best_err = dq.reshape(wb.shape), err
            else:
                take = err < best_err
                best = jnp.where(take, dq.reshape(wb.shape), best); best_err = jnp.minimum(err, best_err)
        best = best.reshape(K, -1)
    if f.rotate:
        best = hadamard(shp[0]).T @ best
    return jnp.moveaxis(best.reshape(shp), 0, contract_axis)
