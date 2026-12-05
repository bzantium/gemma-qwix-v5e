"""Design-variable fake quantizer for the Part 1 sweep: block size x scale format x element format.

Name: "g:<elem>/<block>/<scale>", e.g. g:e2m1/16/e4m3 (NVFP4-like), g:e2m1/32/e8m0 (MXFP4-like),
g:int4/128/bf16 (int4 g128). Blocks run along the contraction axis, one scale per block and output
channel. Elements: int4 symmetric (levels -7..7, scale = amax / 7), e2m1 (+-{0, .5, 1, 1.5, 2, 3, 4,
6}, scale = amax / 6), nf4 (the QLoRA NormalFloat-4 codebook on [-1, 1], scale = amax).
Scales: bf16 (rounded to bfloat16), e4m3 (two-level as in NVFP4: an fp32 per-tensor factor maps the
largest block scale to 448, then each block scale is rounded to float8_e4m3fn), e8m0 (power of two,
rounded up so no element clips; the clip search below can still pull it down a step).
Effective bits = 4 + scale bits / block (bf16 16, e4m3 8, e8m0 8); the per-tensor fp32 is ignored.
Clip search: per block, the clip factor in CLIPS with the lowest squared error (same for all formats).
"""
import jax, jax.numpy as jnp
from q.formats import CLIPS

E2M1 = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
NF4 = jnp.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                 -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                 0.7229568362236023, 1.0])
QMAX = {"int4": 7.0, "e2m1": 6.0, "nf4": 1.0}
SCALE_BITS = {"bf16": 16, "e4m3": 8, "e8m0": 8}

def parse(name):
    elem, block, scale = name[2:].split("/")
    assert elem in QMAX and scale in SCALE_BITS, name
    return elem, int(block), scale

def eff_bits(name):
    elem, block, scale = parse(name)
    return 4 + SCALE_BITS[scale] / block

def _nearest(x, grid):
    """Nearest value of a sorted grid, without a len(grid)-times larger temporary."""
    mid = (grid[1:] + grid[:-1]) / 2
    return grid[jnp.searchsorted(mid, x)]

def _round_elem(x, elem):
    if elem == "int4":
        return jnp.clip(jnp.round(x), -7, 7)
    if elem == "e2m1":
        return jnp.sign(x) * _nearest(jnp.minimum(jnp.abs(x), 6.0), E2M1)
    return _nearest(jnp.clip(x, -1, 1), NF4)

def _round_scale(s, scale, gmax):
    if scale == "bf16":
        return s.astype(jnp.bfloat16).astype(jnp.float32)
    if scale == "e8m0":
        return jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(s, 1e-30))))
    g = jnp.maximum(gmax, 1e-30) / 448.0
    return (s / g).astype(jnp.float8_e4m3fn).astype(jnp.float32) * g

def fq2(w2, name, clip_search=True):
    """(K, N) float32, contraction axis 0 -> fake-quantized float32 (K, N)."""
    elem, b, scale = parse(name)
    K, N = w2.shape
    assert K % b == 0, (K, b)
    wb = w2.reshape(K // b, b, N)
    amax = jnp.max(jnp.abs(wb), axis=1, keepdims=True)
    gmax = jnp.max(amax) / QMAX[elem]  # per-tensor, from the unclipped block scales
    best, best_err = None, None
    for c in (CLIPS if clip_search else (1.0,)):
        s = _round_scale(c * amax / QMAX[elem], scale, gmax)
        s = jnp.where(s == 0, 1.0, s)
        dq = _round_elem(wb / s, elem) * s
        err = jnp.sum((dq - wb) ** 2, axis=1, keepdims=True)
        if best is None:
            best, best_err = dq, err
        else:
            take = err < best_err
            best = jnp.where(take, dq, best); best_err = jnp.minimum(err, best_err)
    return best.reshape(K, N)

def fake_quant_grid(w, name, contract_axis=0, clip_search=True):
    if isinstance(contract_axis, tuple):
        a0, a1 = contract_axis; shp0 = w.shape
        merged = w.reshape(shp0[:a0] + (shp0[a0] * shp0[a1],) + shp0[a1 + 1:])
        return fake_quant_grid(merged, name, a0, clip_search).reshape(shp0)
    w32 = jnp.moveaxis(w.astype(jnp.float32), contract_axis, 0)
    shp = w32.shape
    out = fq2(w32.reshape(shp[0], -1), name, clip_search)
    return jnp.moveaxis(out.reshape(shp), 0, contract_axis)

def sweep_names(blocks=(16, 32, 64, 128), scales=("e8m0", "e4m3", "bf16"), elems=("int4", "e2m1", "nf4")):
    return [f"g:{e}/{b}/{s}" for e in elems for b in blocks for s in scales]
