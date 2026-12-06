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
    N = s.shape[1]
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
