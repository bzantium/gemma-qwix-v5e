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
QMAX = {"int4": 7.0, "e2m1": 6.0, "nf4": 1.0, "int4a": 15.0, "int4f": 8.0}
# int4f: uniform 16 levels -7..8 (scale = amax / 8), the same level layout as NF4 (7 negative, 0, 8 positive),
# a control for the 16th level NF4 gets over symmetric int4 and E2M1
SCALE_BITS = {"bf16": 16, "e4m3": 8, "e8m0": 8, "e8m0ocp": 8,
              # scale-mantissa sweep: m<k> = a scale with k mantissa bits and an exponent wide enough
              # for one tensor (counted as 8 bits; E8M0 is m0, E4M3 is m3 with a bounded exponent)
              "m0": 8, "m1": 8, "m2": 8, "m3": 8,
              # u<k>: m<k> plus the round-up candidate (smallest grid value >= amax / qmax), so u0
              # gets the same candidates as the E8M0 search (review round 2, F1: m<k> never rounds up)
              "u0": 8, "u1": 8, "u2": 8, "u3": 8}
ZERO_BITS = {"int4a": 4}  # asymmetric int4 stores a 4-bit zero point per block (GPTQ-style packing)
EMAX = {"e2m1": 2, "int4": 2, "nf4": 0}  # largest element exponent, for OCP MX scale rounding

def parse(name):
    elem, block, scale = name[2:].split("/")
    assert elem in QMAX and scale in SCALE_BITS, name
    return elem, int(block), scale

def eff_bits(name, K=None):
    """Block 0 means one scale (and zero) per output channel over the whole contraction axis
    (Part 3, P3-0); its bits depend on K, about 4.005 at K = 3840."""
    elem, block, scale = parse(name)
    block = block or K or float("inf")
    return 4 + (SCALE_BITS[scale] + ZERO_BITS.get(elem, 0)) / block

def _nearest(x, grid):
    """Nearest value of a sorted grid as a sum of steps at the midpoints: elementwise compares only
    (a table gather over every weight is very slow on TPU), no len(grid)-times larger temporary."""
    out = jnp.full_like(x, grid[0])
    for k in range(len(grid) - 1):
        mid = (grid[k] + grid[k + 1]) / 2
        out = out + jnp.where(x > mid, grid[k + 1] - grid[k], 0.0)
    return out

def _round_elem(x, elem):
    if elem == "int4":
        return jnp.clip(jnp.round(x), -7, 7)
    if elem == "int4a":
        return jnp.clip(jnp.round(x), 0, 15)
    if elem == "int4f":
        return jnp.clip(jnp.round(x), -7, 8)
    if elem == "e2m1":
        return jnp.sign(x) * _nearest(jnp.minimum(jnp.abs(x), 6.0), E2M1)
    return _nearest(jnp.clip(x, -1, 1), NF4)

def _round_scale(s, scale, gmax):
    if scale in ("m0", "m1", "m2", "m3"):
        k = int(scale[1])
        e = jnp.floor(jnp.log2(jnp.maximum(s, 1e-30)))
        m = s / jnp.exp2(e)                      # in [1, 2)
        return jnp.round(m * 2 ** k) / 2 ** k * jnp.exp2(e)
    if scale == "bf16":
        return s.astype(jnp.bfloat16).astype(jnp.float32)
    if scale == "e8m0":
        return jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(s, 1e-30))))
    g = jnp.maximum(gmax, 1e-30) / 448.0
    return (s / g).astype(jnp.float8_e4m3fn).astype(jnp.float32) * g

def fq2(w2, name, clip_search=True):
    """(K, N) float32, contraction axis 0 -> fake-quantized float32 (K, N).

    Candidates per block, best squared error wins (the same rule for every format):
      bf16 / e4m3 scales: clip factors CLIPS on the block range.
      e8m0: power-of-two scales 2^(ceil(log2(s)) - k), k in {0, 1, 2} (round up, or one or two
        steps down and let the top elements saturate), so E8M0 is not handicapped by rounding up.
      e8m0ocp: the OCP MX rule only, 2^(floor(log2(amax)) - emax_elem), no search (the MXFP4 label).
      int4a (asymmetric, levels 0..15, zero point rounded to an integer): clip factors on min and max.
    """
    elem, b, scale = parse(name)
    K, N = w2.shape
    b = b or K   # block 0: per channel
    assert K % b == 0, (K, b)
    wb = w2.reshape(K // b, b, N)
    if elem == "int4a":
        lo = jnp.min(wb, axis=1, keepdims=True); hi = jnp.max(wb, axis=1, keepdims=True)
        gmax = jnp.max(hi - lo) / 15.0
        cands = []
        for c in (CLIPS if clip_search else (1.0,)):
            s = _round_scale(c * (hi - lo) / 15.0, scale, gmax)
            s = jnp.where(s == 0, 1.0, s)
            z = jnp.clip(jnp.round(-c * lo / s), 0, 15)
            cands.append((jnp.clip(jnp.round(wb / s) + z, 0, 15) - z) * s)
    else:
        amax = jnp.max(jnp.abs(wb), axis=1, keepdims=True)
        gmax = jnp.max(amax) / QMAX[elem]  # per-tensor, from the unclipped block scales
        if scale == "e8m0":
            e = jnp.ceil(jnp.log2(jnp.maximum(amax / QMAX[elem], 1e-30)))
            scales = [jnp.exp2(e - k) for k in ((0, 1, 2) if clip_search else (0,))]
        elif scale == "e8m0ocp":
            scales = [jnp.exp2(jnp.floor(jnp.log2(jnp.maximum(amax, 1e-30))) - EMAX[elem])]
        elif scale[0] == "u":
            k = int(scale[1]); s0 = jnp.maximum(amax / QMAX[elem], 1e-30)
            e = jnp.floor(jnp.log2(s0))
            up = jnp.ceil(s0 / jnp.exp2(e) * 2 ** k) / 2 ** k * jnp.exp2(e)   # round up on the k-bit grid
            scales = [up] + [_round_scale(c * amax / QMAX[elem], "m" + scale[1], gmax)
                             for c in (CLIPS if clip_search else (1.0,))]
        else:
            scales = [_round_scale(c * amax / QMAX[elem], scale, gmax) for c in (CLIPS if clip_search else (1.0,))]
        cands = []
        for s in scales:
            s = jnp.where(s == 0, 1.0, s)
            cands.append(_round_elem(wb / s, elem) * s)
    best, best_err = None, None
    for dq in cands:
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

# Named formats placed on the frontier (closest grid point; per-tensor second-level scales ignored)
NAMED = {"MXFP4": "g:e2m1/32/e8m0ocp", "NVFP4": "g:e2m1/16/e4m3", "int4 g128 asym (GPTQ/AWQ style)": "g:int4a/128/bf16",
         "int4 g128 sym": "g:int4/128/bf16", "int4 g32 (q4_0 style)": "g:int4/32/bf16", "NF4 g64 (QLoRA)": "g:nf4/64/bf16"}
