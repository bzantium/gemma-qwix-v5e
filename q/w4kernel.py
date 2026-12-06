"""Part 3: fused 4-bit weight x bf16 activation matmul for decode on TPU v5e (Pallas), first cut.

Format: int4 codes q in [0, 15] with one bf16 scale s and one zero point z per block of 128 input
rows and output column (Part 2's int4 g128 asym), so w = (q - z) * s. The kernel never builds w:
per 128-row block it multiplies x by the raw codes on the MXU and applies the block's scale and
zero point to the (M, tn) partial sum,

    y = sum_b s_b * (x_b @ q_b) - (sum_k x_b) * (s_b * z_b)

with zs = s * z precomputed and the per-block sums of x taken in the kernel. Scale blocks are (tk/128, tn):
Pallas TPU needs tk/128 to be a multiple of 8 or tk = K (K = 3840 has 30 blocks, so tk = K there).

Two weight carriers:
  "u4"   jnp.uint4 (K, N) handed to the kernel as is (Mosaic's own int4 layout)
  "i32n" int32 (K, N/8): nibble i of word [k, c] in output tile t is q[k, t*tn + i*tn/8 + c],
         unpacked with shift and mask on the VPU (N must be a multiple of tn, tn of 1024)
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BLK = 128


def quantize_asym(w, blk=BLK):
    """RTN int4 asym per (blk rows, column), no clip search: codes (K, N) uint8, s, z (K/blk, N)."""
    K, N = w.shape
    wb = w.reshape(K // blk, blk, N).astype(jnp.float32)
    lo, hi = wb.min(1), wb.max(1)
    s = jnp.maximum(hi - lo, 1e-8) / 15.0
    z = jnp.clip(jnp.round(-lo / s), 0, 15)
    q = jnp.clip(jnp.round(wb / s[:, None]) + z[:, None], 0, 15).reshape(K, N)
    return q.astype(jnp.uint8), s.astype(jnp.bfloat16), z.astype(jnp.bfloat16)


def ref_matmul(x, q, s, z, blk=BLK):
    K, N = q.shape
    w = (q.reshape(K // blk, blk, N).astype(jnp.float32) - z[:, None].astype(jnp.float32)) * s[:, None].astype(jnp.float32)
    return jnp.dot(x.astype(jnp.float32), w.reshape(K, N), precision="highest")


def pack_i32n(q, tn):
    """(K, N) codes -> (K, N/8) int32, 8 sub-tiles of width tn/8 per output tile of width tn."""
    K, N = q.shape
    assert N % tn == 0 and tn % 8 == 0
    t = np.asarray(q, np.uint32).reshape(K, N // tn, 8, tn // 8)
    word = np.zeros((K, N // tn, tn // 8), np.uint32)
    for i in range(8):
        word |= t[:, :, i, :] << np.uint32(4 * i)
    return jnp.asarray(word.reshape(K, N // 8).view(np.int32))


def _kernel(x_ref, w_ref, s_ref, zs_ref, o_ref, acc_ref, *, carrier, tk, tn, nk):
    k = pl.program_id(1)

    @pl.when(k == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    nb = tk // BLK
    x = x_ref[...]
    xs = [x[:, j * BLK:(j + 1) * BLK].astype(jnp.float32).sum(-1, keepdims=True) for j in range(nb)]
    if carrier == "u4":
        subs = [(slice(0, tn), w_ref[...].astype(jnp.float32).astype(jnp.bfloat16))]
    else:
        w = w_ref[...]
        tn8 = tn // 8
        subs = [(slice(i * tn8, (i + 1) * tn8),
                 ((w >> (4 * i)) & 15).astype(jnp.float32).astype(jnp.bfloat16)) for i in range(8)]
    for cols, q in subs:
        acc = acc_ref[:, cols]
        for j in range(nb):
            part = jnp.dot(x[:, j * BLK:(j + 1) * BLK], q[j * BLK:(j + 1) * BLK, :],
                           preferred_element_type=jnp.float32)
            sj = s_ref[j:j + 1, cols].astype(jnp.float32)
            zj = zs_ref[j:j + 1, cols].astype(jnp.float32)
            acc = acc + part * sj - xs[j] * zj
        acc_ref[:, cols] = acc

    @pl.when(k == nk - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("carrier", "tk", "tn", "interpret"))
def w4_matmul(x, w, s, zs, *, carrier="i32n", tk=512, tn=1024, interpret=False):
    """x (M, K) bf16; w carrier; s, zs (K/128, N) bf16. Returns (M, N) bf16."""
    M, K = x.shape
    N = s.shape[-1]
    if M > MT:   # prefill-size inputs (P3-6 full windows): row chunks in a loop, weights read once per chunk
        nc = -(-M // MT)
        xc = jnp.pad(x, ((0, nc * MT - M), (0, 0))).reshape(nc, MT, K)
        y = jax.lax.map(lambda xi: w4mm(xi, w, s, zs, b=b, conv=conv, tk=tk, tn=tn, interpret=interpret,
                                        probe=probe, nbuf=nbuf), xc)
        return y.reshape(nc * MT, N)[:M]
    Mp = max(8, -(-M // 8) * 8)
    xp = jnp.pad(x, ((0, Mp - M), (0, 0)))
    nk = K // tk
    assert K % tk == 0 and ((tk // BLK) % 8 == 0 or tk == K), (K, tk)
    wspec = (pl.BlockSpec((tk, tn), lambda n, k: (k, n)) if carrier == "u4"
             else pl.BlockSpec((tk, tn // 8), lambda n, k: (k, n)))
    out = pl.pallas_call(
        functools.partial(_kernel, carrier=carrier, tk=tk, tn=tn, nk=nk),
        grid=(N // tn, nk),
        in_specs=[pl.BlockSpec((Mp, tk), lambda n, k: (0, k)), wspec,
                  pl.BlockSpec((tk // BLK, tn), lambda n, k: (k, n)),
                  pl.BlockSpec((tk // BLK, tn), lambda n, k: (k, n))],
        out_specs=pl.BlockSpec((Mp, tn), lambda n, k: (0, n)),
        out_shape=jax.ShapeDtypeStruct((Mp, N), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((Mp, tn), jnp.float32)],
        compiler_params=None if interpret else pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=interpret,
    )(xp, w, s, zs)
    return out[:M]


def prepare(q, s, z, carrier, tn):
    zs = (s.astype(jnp.float32) * z.astype(jnp.float32)).astype(jnp.bfloat16)
    w = q.astype(jnp.uint4) if carrier == "u4" else pack_i32n(q, tn)
    return w, s, zs


# ----------------------------------------------------------------------------------------------
# Generalized kernel (Part 3, P3-2): block size, symmetric or asymmetric codes, two unpack paths.
#
# Formats: block b in {128, 32, 0 (= per output channel over all of K)}; asym codes q in [0, 15]
# with zero point z, w = (q - z) * s; sym codes stored as q = c + 8 (c in [-7, 7]), so z = 8.
# Unpack paths ("conv"):
#   "f32"    uint4 tile -> f32 -> bf16 (two converts per weight; v0's path)
#   "magic"  int32 words holding 8 codes; (w >> 4j) & 0x000F000F | 0x43004300 gives two bf16 values
#            128 + q per 32-bit lane (bf16 0x4300 = 128, the low mantissa bits = q), bitcast to bf16
#            with pltpu.bitcast. Three integer ops per two weights and no convert; the 128 offset is
#            folded into the zero point (z + 128).
# Layout for "magic" (`pack_magic`): per (tk, tn) tile, word [p, c] of the (tk/4, tn/2) word tile
# holds, for j = 2h + g, code q[h*tk/2 + 2p, g*tn/2 + c] in bits 4j..4j+3 and q[h*tk/2 + 2p + 1, ...]
# in bits 16+4j..16+4j+3, so bitcast gives a (tk/2, tn/2) tile in natural row order. Needs tn/2 and
# tk/2 multiples of 128 (3840 = 2 x 1920 works).
# Scales: b >= 128 (and per channel) apply s to the per-block partial sum (per channel: once at the
# end); b = 32 multiplies the dequantized tile in VMEM before the dot.
# ----------------------------------------------------------------------------------------------

MAGIC_OR = 0x43004300
MT = 32    # largest row block per pallas_call (decode uses 8; 128 overflows VMEM on down's tiles)
MAGIC_OFF = 128.0


def quantize(w, b, sym):
    """RTN, no clip search -> codes (K, N) uint8 in [0, 15], s (G, N) bf16, z (G, N) bf16 (8 if sym)."""
    K, N = w.shape
    b = b or K
    wb = w.reshape(K // b, b, N).astype(jnp.float32)
    if sym:
        s = jnp.maximum(jnp.abs(wb).max(1), 1e-8) / 7.0
        q = jnp.clip(jnp.round(wb / s[:, None]), -7, 7) + 8
        z = jnp.full_like(s, 8.0)
    else:
        lo, hi = wb.min(1), wb.max(1)
        s = jnp.maximum(hi - lo, 1e-8) / 15.0
        z = jnp.clip(jnp.round(-lo / s), 0, 15)
        q = jnp.clip(jnp.round(wb / s[:, None]) + z[:, None], 0, 15)
    return q.reshape(K, N).astype(jnp.uint8), s.astype(jnp.bfloat16), z.astype(jnp.bfloat16)


def ref(x, q, s, z, b):
    K, N = q.shape
    b = b or K
    w = (q.reshape(K // b, b, N).astype(jnp.float32) - z[:, None].astype(jnp.float32)) * s[:, None].astype(jnp.float32)
    return jnp.dot(x.astype(jnp.float32), w.reshape(K, N), precision="highest")


def pack_magic(q, tk, tn):
    K, N = q.shape
    assert K % tk == 0 and N % tn == 0 and tk % 4 == 0 and tn % 2 == 0
    t = np.asarray(q, np.uint32).reshape(K // tk, 2, tk // 4, 2, N // tn, 2, tn // 2)  # kt, h, p, odd, nt, g, c
    word = np.zeros((K // tk, tk // 4, N // tn, tn // 2), np.uint32)
    for h in range(2):
        for g in range(2):
            j = 2 * h + g
            word |= t[:, h, :, 0, :, g, :] << np.uint32(4 * j)
            word |= t[:, h, :, 1, :, g, :] << np.uint32(16 + 4 * j)
    return jnp.asarray(word.reshape(K // 4, N // 2).view(np.int32))


def _tiles(w_ref, conv, tk, tn):
    """[(row0, col0, bf16 tile of codes (+128 if magic))] covering the (tk, tn) weight tile."""
    if conv == "f32":
        return [(0, 0, w_ref[...].astype(jnp.float32).astype(jnp.bfloat16))]
    w = w_ref[...]
    out = []
    for h in range(2):
        for g in range(2):
            j = 2 * h + g
            t = ((w >> (4 * j)) & 0x000F000F) | MAGIC_OR
            out.append((h * tk // 2, g * tn // 2, pltpu.bitcast(t, jnp.bfloat16)))
    return out


def _kernel2(x_ref, w_ref, s_ref, zs_ref, o_ref, acc_ref, xs_ref, *, conv, b, tk, tn, nk, probe="", z8=False):
    off_ = MAGIC_OFF if conv == "magic" else 0.0

    def zterm(zr, sr):   # z8: zs_ref holds the int8 zero point; s * (z + off) formed here in f32
        return sr * (zr + off_) if z8 else zr

    k = pl.program_id(1)

    @pl.when(k == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)
        xs_ref[...] = jnp.zeros_like(xs_ref)

    x = x_ref[...]
    off = MAGIC_OFF if conv == "magic" else 0.0
    if probe == "unpack":   # diagnostic: unpack only, no dot (sum the tiles so nothing is dead code)
        for r0, c0, q in _tiles(w_ref, conv, tk, tn):
            acc_ref[:, c0:c0 + q.shape[1]] += q[:8].astype(jnp.float32)
    elif probe == "dot":    # diagnostic: dots on a constant bf16 tile, weights read but not unpacked
        q = jnp.full((tk // 2, tn // 2), 1.0, jnp.bfloat16) + w_ref[0:1, :].astype(jnp.bfloat16)[:, :1]
        for h in range(2):
            for g in range(2):
                acc_ref[:, g * tn // 2:(g + 1) * tn // 2] += jnp.dot(x[:, h * tk // 2:(h + 1) * tk // 2], q,
                                                                   preferred_element_type=jnp.float32)
    elif probe in ("dotT", "fullT"):   # diagnostic: weight tile as the streamed (LHS) operand: y^T = W^T x^T
        tiles = ([(h * tk // 2, g * tn // 2, jnp.full((tk // 2, tn // 2), 1.0, jnp.bfloat16)) for h in range(2) for g in range(2)]
                 if probe == "dotT" else _tiles(w_ref, conv, tk, tn))
        for r0, c0, q in tiles:
            rows, cols = q.shape
            yT = jax.lax.dot_general(q, x[:, r0:r0 + rows], (((0,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            acc_ref[:, c0:c0 + cols] += yT.T
    for r0, c0, q in ([] if probe else _tiles(w_ref, conv, tk, tn)):
        rows, cols = q.shape
        cs = slice(c0, c0 + cols)
        if b == 0:          # per channel: plain dot, scale at the end
            acc_ref[:, cs] += jnp.dot(x[:, r0:r0 + rows], q, preferred_element_type=jnp.float32)
        elif b >= 128:      # scale each 128-row (or b-row) block's partial sum
            g = b
            acc = acc_ref[:, cs]
            for j in range(rows // g):
                xr = x[:, r0 + j * g:r0 + (j + 1) * g]
                part = jnp.dot(xr, q[j * g:(j + 1) * g], preferred_element_type=jnp.float32)
                bi = (r0 + j * g) // g
                sj = s_ref[bi:bi + 1, cs].astype(jnp.float32)
                zj = zterm(zs_ref[bi:bi + 1, cs].astype(jnp.float32), sj)
                acc = acc + part * sj - xr.astype(jnp.float32).sum(-1, keepdims=True) * zj
            acc_ref[:, cs] = acc
        else:               # small blocks: dequantize the tile in VMEM, then one dot
            nbl = rows // b
            sb = s_ref[r0 // b:r0 // b + nbl, cs].astype(jnp.float32)
            zb = zs_ref[r0 // b:r0 // b + nbl, cs].astype(jnp.float32)   # here zs holds z (+ off)
            if z8:
                zb = zb + off_
            wq = (q.astype(jnp.float32).reshape(nbl, b, cols) - zb[:, None]) * sb[:, None]
            acc_ref[:, cs] += jnp.dot(x[:, r0:r0 + rows], wq.reshape(rows, cols).astype(jnp.bfloat16),
                                      preferred_element_type=jnp.float32)
    if b == 0:
        xs_ref[...] += jnp.broadcast_to(x.astype(jnp.float32).sum(-1, keepdims=True), xs_ref.shape)

    @pl.when(k == nk - 1)
    def _():
        if b == 0:
            sf = s_ref[...].astype(jnp.float32)
            y = acc_ref[...] * sf - xs_ref[:, :1] * zterm(zs_ref[...].astype(jnp.float32), sf)
            o_ref[...] = y.astype(o_ref.dtype)
        else:
            o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def prepare2(q, s, z, b, conv, tk, tn, s3=False, z8=False):
    """Weights for w4mm: carrier, s, and zs = s * (z + off) for b >= 128 / per channel, or z + off
    for b = 32 (applied before the scale in VMEM)."""
    off = MAGIC_OFF if conv == "magic" else 0.0
    zf = z.astype(jnp.float32) + off
    zs = zf if (b and b < 128) else s.astype(jnp.float32) * zf
    w = q.astype(jnp.uint4) if conv == "f32" else pack_magic(q, tk, tn)
    zs = z.astype(jnp.int8) if z8 else zs.astype(jnp.float32)
    if s3 and b:   # scales as (K/tk, tk/b, N): one (tk/b, tn) block per grid step, any tk (P3-2 step b)
        g = tk // b
        s, zs = s.reshape(-1, g, s.shape[-1]), zs.reshape(-1, g, zs.shape[-1])
    return w, s, zs


@functools.partial(jax.jit, static_argnames=("b", "conv", "tk", "tn", "interpret", "probe", "nbuf"))
def w4mm(x, w, s, zs, *, b=128, conv="magic", tk=1024, tn=1024, interpret=False, probe="", nbuf=2):
    M, K = x.shape
    N = s.shape[-1]
    if M > MT:   # prefill-size inputs (P3-6 full windows): row chunks in a loop, weights read once per chunk
        nc = -(-M // MT)
        xc = jnp.pad(x, ((0, nc * MT - M), (0, 0))).reshape(nc, MT, K)
        y = jax.lax.map(lambda xi: w4mm(xi, w, s, zs, b=b, conv=conv, tk=tk, tn=tn, interpret=interpret,
                                        probe=probe, nbuf=nbuf), xc)
        return y.reshape(nc * MT, N)[:M]
    Mp = max(8, -(-M // 8) * 8)
    xp = jnp.pad(x, ((0, Mp - M), (0, 0)))
    nk = K // tk
    assert K % tk == 0 and N % tn == 0, (K, tk, N, tn)
    assert conv != "magic" or (tk // 2) % max(b, 8) == 0, ("magic tile halves must hold whole blocks", tk, b)
    if b and s.ndim == 3:
        g = tk // b
        assert s.shape[1] == g, (s.shape, tk, b)
        sspec = pl.BlockSpec((None, g, tn), lambda n, k: (k, 0, n))
    elif b:
        g = tk // b
        assert g % 8 == 0 or tk == K, (K, tk, b)
        sspec = pl.BlockSpec((g, tn), lambda n, k: (k, n))
    else:
        sspec = pl.BlockSpec((1, tn), lambda n, k: (0, n))
    wkw = {} if nbuf == 2 else dict(pipeline_mode=pl.Buffered(nbuf))
    wspec = (pl.BlockSpec((tk, tn), lambda n, k: (k, n), **wkw) if conv == "f32"
             else pl.BlockSpec((tk // 4, tn // 2), lambda n, k: (k, n), **wkw))
    out = pl.pallas_call(
        functools.partial(_kernel2, conv=conv, b=b, tk=tk, tn=tn, nk=nk, probe=probe, z8=zs.dtype == jnp.int8),
        grid=(N // tn, nk),
        in_specs=[pl.BlockSpec((Mp, tk), lambda n, k: (0, k)), wspec, sspec, sspec],
        out_specs=pl.BlockSpec((Mp, tn), lambda n, k: (0, n)),
        out_shape=jax.ShapeDtypeStruct((Mp, N), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((Mp, tn), jnp.float32), pltpu.VMEM((Mp, 128), jnp.float32)],
        compiler_params=None if interpret else pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=interpret,
    )(xp, w, s, zs)
    return out[:M]
