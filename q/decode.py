"""Part 3: resident decode of Gemma 4 (Tunix NNX model) with every linear weight held in a chosen
storage format, for decode speed (P3-1, P3-4) and the kernel-vs-XLA output check (P3-6).

Each linear weight (q, kv, k, attn_vec einsums and the three MLP projections) is replaced by a
`QW` pytree: the stored arrays plus static metadata (path, shapes, block, optional Hadamard block).
`patch()` makes Tunix's `Einsum` and `nnx.Linear` dispatch to `qmatmul` when they hold a QW, so the
model, its KV cache and its attention code are Tunix's own.

Paths ("kind"):
  bf16        x @ W
  int8pc      (x @ int8.astype(bf16)) * s            (per output channel)
  int4pc      (x @ int4.astype(bf16)) * s
  g128x       int4 g128 asym through XLA: per shape the best of dequantize-then-dot and per-block
              dot, unpadded or with the batch padded to 8 rows (from P32 v2, `XLA_BEST`)
  k128 / k32 / kpc   the Pallas kernel (q/w4kernel.py w4mm): int4 g128 asym, g32 sym, per channel asym
  gmm         tokamax gmm_v2 (0.0.18.dev20261116) called as tpu-inference PR #4056 routes v5e int4 g128
              W4A16 (sharded_quantized_matmul, single chip): symmetric int4 g128 codes, bf16 scale
              [G, N] passed as [1, G, 1, N], maybe_quantize_lhs=False (P3-8)
  gmmz        the same gmm_v2 call on k128's asymmetric codes (q - 8 as int4) plus the zero-point term
              x_blocksum @ (s * (z - 8)) in XLA, so outputs match g128x / k128 (P3-8)
`had`: Part 2's online rotation: the weight is quantized as blockdiag(H_h) W and the activation is
rotated by blockdiag(H_h) before the matmul (h = had_block(K): 256 for K = 3840, 1024 otherwise).
Codes are RTN without clip search (speed does not depend on code values; brief, Gate A).
"""
from __future__ import annotations

import dataclasses
import functools
import re
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from q.gptq_awq import had_block, hadamard, rot_k
from q.w4kernel import BLK, prepare2, quantize, w4mm

INTERPRET = jax.default_backend() == "cpu"   # Pallas interpret mode for CPU tests
LINEAR_RE = re.compile(r"(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)")

# P32 v2, batch 1: best XLA path for int4 g128 asym per (K, N): (variant, pad to 8 rows)
XLA_BEST = {(3840, 4096): ("bd", False), (3840, 8192): ("bd", True), (3840, 15360): ("bd", True),
            (4096, 3840): ("bd", False), (8192, 3840): ("deq", True), (15360, 3840): ("bd", True),
            (3840, 512): ("bd", False)}


@functools.partial(jax.tree_util.register_dataclass, data_fields=["arrays"],
                   meta_fields=["kind", "t", "shape", "K", "N", "had", "tk", "tn", "conv", "dtype"])
@dataclasses.dataclass
class QW:
    arrays: tuple
    kind: str
    t: str
    shape: tuple
    K: int
    N: int
    had: int
    tk: int
    tn: int
    conv: str
    dtype: str = "bfloat16"

    @property
    def nbytes(self):
        return int(sum(a.size * (0.5 if a.dtype in (jnp.int4, jnp.uint4) else a.dtype.itemsize) for a in self.arrays))


def to_kn(w, t):
    if t in ("q_einsum", "k_einsum"):          # (N, D, H)
        return jnp.transpose(w, (1, 0, 2)).reshape(w.shape[1], -1)
    if t == "kv_einsum":                       # (2, K, D, H)
        return jnp.transpose(w, (2, 0, 1, 3)).reshape(w.shape[2], -1)
    if t == "attn_vec_einsum":                 # (N, H, D)
        return w.reshape(-1, w.shape[-1])
    return w


def pick_tiles(K, N, b, conv):
    """Tile sizes for w4mm, from the P3-2 tile sweep (s2/s3): the whole of K per tile where it fits
    (K = 3840, 4096; 4096 for K = 8192; 3840 for K = 15360), tn = 1024 for N = 4096 / 8192 / 15360,
    1280 for N = 3840 (3840 when K = 15360), N itself below 1024."""
    tk = {3840: 3840, 4096: 4096, 8192: 4096, 15360: 3840}.get(K)
    if tk is None:
        tk = next((t for t in (4096, 3840, 2048, 1024, 512, 256) if K % t == 0), K)
    if N < 1024:
        tn = N
    elif N == 3840:
        tn = 3840 if K == 15360 and (b == 0 or b >= 128) else 1280   # g32 dequantizes in VMEM: tn 3840 overflows
    else:
        tn = next((t for t in (1024, 1280, 512, 256) if N % t == 0), N)
    return tk, tn


def make_qw(w, t, kind, had=False, conv="magic", tiles=None):
    """w: the Tunix weight (any layout, float). Returns a QW on w's device."""
    w2 = to_kn(w, t).astype(jnp.float32)
    K, N = w2.shape
    h = had_block(K) if had else 0
    if h:
        w2 = rot_k(w2, h)
    tk = tn = 0
    if kind == "bf16":
        arrays = (w2.astype(jnp.bfloat16),)
    elif kind in ("int8pc", "int4pc"):
        qmax, dt = (127, jnp.int8) if kind == "int8pc" else (7, jnp.int4)
        s = jnp.maximum(jnp.abs(w2).max(0, keepdims=True), 1e-8) / qmax
        arrays = (jnp.clip(jnp.round(w2 / s), -qmax, qmax).astype(dt), s.astype(jnp.bfloat16))
    elif kind == "g128x":
        q, s, z = quantize(w2, 128, False)
        arrays = (q.astype(jnp.uint4), s, z)
    elif kind == "gmm":
        q, s, _ = quantize(w2, 128, True)
        arrays = ((q.astype(jnp.int8) - 8).astype(jnp.int4), s)
    elif kind == "gmmz":
        q, s, z = quantize(w2, 128, False)
        c = (s.astype(jnp.float32) * (z.astype(jnp.float32) - 8)).astype(jnp.bfloat16)
        arrays = ((q.astype(jnp.int8) - 8).astype(jnp.int4), s, c)
    elif kind in ("k128", "k32", "kpc"):
        b, sym = {"k128": (128, False), "k32": (32, True), "kpc": (0, False)}[kind]
        q, s, z = quantize(w2, b, sym)
        tk, tn = tiles or pick_tiles(K, N, b, conv)
        arrays = prepare2(q, s, z, b, conv, tk, tn, s3=bool(b), z8=True)
    else:
        raise ValueError(kind)
    return QW(arrays=tuple(arrays), kind=kind, t=t, shape=tuple(w.shape), K=K, N=N, had=h, tk=tk, tn=tn, conv=conv)


def _rot_x(x2, h):
    M, K = x2.shape
    H = hadamard(h).astype(jnp.bfloat16)
    return jnp.einsum("mbi,ij->mbj", x2.reshape(M, K // h, h), H).reshape(M, K)


def _g128x(x2, q, s, z, K, N):
    variant, pad = XLA_BEST.get((K, N), ("bd", False))
    M = x2.shape[0]
    if pad and M < 8:
        x2 = jnp.pad(x2, ((0, 8 - M), (0, 0)))
    m, nb = x2.shape[0], K // BLK
    if variant == "deq":
        w = ((q.astype(jnp.bfloat16).reshape(nb, BLK, N) - z[:, None]) * s[:, None]).reshape(K, N)
        y = x2 @ w
    else:
        cd = jnp.float32 if INTERPRET else jnp.bfloat16   # CPU XLA has no bf16 x bf16 -> f32 dot
        part = jnp.einsum("mkb,kbn->mkn", x2.reshape(m, nb, BLK).astype(cd), q.astype(cd).reshape(nb, BLK, N),
                          preferred_element_type=jnp.float32)
        xs = x2.astype(jnp.float32).reshape(m, nb, BLK).sum(-1)
        sf = s.astype(jnp.float32)
        y = ((part * sf[None]).sum(1) - xs @ (sf * z.astype(jnp.float32))).astype(jnp.bfloat16)
    return y[:M]


def _gmm_tiling(req):
    """tpu-inference's _safe_calculate_tiling (layers/common/linear.py at PR #4056 head 35cfa6f)."""
    from tokamax._src.ops.gmm_v2.gmm_v2 import calculate_tiling_from_request
    tiles = calculate_tiling_from_request(req)
    if getattr(tiles, "lhs_buffer_count", 2) > 2:
        lim = max(1, req.vmem_limit_bytes - 1024 * 1024)
        if calculate_tiling_from_request(dataclasses.replace(req, vmem_limit_bytes=lim)) != tiles:
            tiles = dataclasses.replace(tiles, lhs_buffer_count=2)
    return tiles


def _gmm(x2, q, s, c=None):
    """The gmm_v2 call of tpu-inference's sharded_quantized_matmul (one group, no bias)."""
    from tokamax._src.ops.gmm_v2.gmm_v2 import gmm_v2
    M = x2.shape[0]
    y = gmm_v2(lhs=x2, rhs=q[None], group_sizes=jnp.array([M], jnp.int32), rhs_scale=s[None, :, None, :],
               rhs_bias=None, group_offset=jnp.array([0], jnp.int32), tile_info=_gmm_tiling,
               zero_initialize=False, preferred_element_type=x2.dtype, maybe_quantize_lhs=False)
    if c is not None:
        xs = x2.astype(jnp.float32).reshape(M, c.shape[0], -1).sum(-1)
        y = (y.astype(jnp.float32) - xs @ c.astype(jnp.float32)).astype(jnp.bfloat16)
    return y


def qmatmul(qw: QW, x2):
    """x2 (M, K) bf16 -> (M, N) bf16."""
    x2 = x2.astype(jnp.bfloat16)
    if qw.had:
        x2 = _rot_x(x2, qw.had)
    a = qw.arrays
    if qw.kind == "bf16":
        return x2 @ a[0]
    if qw.kind in ("int8pc", "int4pc"):
        return ((x2 @ a[0].astype(jnp.bfloat16)) * a[1]).astype(jnp.bfloat16)
    if qw.kind == "g128x":
        return _g128x(x2, a[0], a[1], a[2], qw.K, qw.N)
    if qw.kind in ("gmm", "gmmz"):
        return _gmm(x2, *a)
    b = {"k128": 128, "k32": 32, "kpc": 0}[qw.kind]
    return w4mm(x2, a[0], a[1], a[2], b=b, conv=qw.conv, tk=qw.tk, tn=qw.tn, interpret=INTERPRET)


def apply_qw(qw: QW, x):
    """The Tunix einsum / Linear call for a QW, in the module's own input and output layout."""
    t = qw.t
    if t in ("q_einsum", "k_einsum"):            # BTD,NDH->BTNH
        B, T, D = x.shape
        N_, _, H = qw.shape
        return qmatmul(qw, x.reshape(B * T, D)).reshape(B, T, N_, H)
    if t == "kv_einsum":                         # BSD,CKDH->CBSKH
        B, S, D = x.shape
        C, Kh, _, H = qw.shape
        y = qmatmul(qw, x.reshape(B * S, D)).reshape(B, S, C, Kh, H)
        return jnp.transpose(y, (2, 0, 1, 3, 4))
    if t == "attn_vec_einsum":                   # BTNH,NHD->BTD
        B, T = x.shape[:2]
        return qmatmul(qw, x.reshape(B * T, -1)).reshape(B, T, -1)
    lead = x.shape[:-1]                          # nnx.Linear (in, out)
    return qmatmul(qw, x.reshape(-1, x.shape[-1])).reshape(*lead, qw.N)


_patched = False


def patch():
    """Route Tunix Einsum and nnx.Linear calls to apply_qw when their weight is a QW."""
    global _patched
    if _patched:
        return
    from tunix.models.gemma4 import layers as gl
    e_call, l_call = gl.Einsum.__call__, nnx.Linear.__call__

    def einsum_call(self, x):
        if isinstance(self.w.value, QW):
            return apply_qw(self.w.value, x)
        return e_call(self, x)

    def linear_call(self, x, *a, **k):
        if isinstance(self.kernel.value, QW):
            return apply_qw(self.kernel.value, x)
        return l_call(self, x, *a, **k)

    gl.Einsum.__call__ = einsum_call
    nnx.Linear.__call__ = linear_call
    _patched = True


def quantize_model(model, kind, had=False, conv="magic", device=None, log=print):
    """Replace every linear weight of `model` (weights anywhere, e.g. the host) by a QW on `device`;
    move every other parameter there too. Returns {type: bytes}."""
    device = device or jax.devices()[0]
    patch()
    nbytes = {}
    for path, mod in model.iter_modules():
        ps = "/".join(str(p) for p in path)
        m = LINEAR_RE.search(ps)
        if not m or not ps.endswith(m.group(1)):
            continue
        var = mod.w if hasattr(mod, "w") else mod.kernel
        w = jax.device_put(var.value, device)
        qw = make_qw(w, m.group(1), kind, had=had, conv=conv)
        var.value = qw
        nbytes[m.group(1)] = nbytes.get(m.group(1), 0) + qw.nbytes
        del w
    # everything else to the device
    gdef, state = nnx.split(model)
    state = jax.device_put(state, device)
    nnx.update(model, state)
    return nbytes


def decode_fns(model, cache_size):
    """(prefill(tokens) -> (logits_last, cache), steps(cache, tok, pos0, n) -> (tokens, cache)), jitted,
    greedy, no padding (all prompt tokens valid)."""
    from tunix.generate import utils as gu
    gdef, state = nnx.split(model)

    @functools.partial(jax.jit, donate_argnums=(2,))
    def prefill(state, tokens, cache):
        """Fill the cache one position at a time with the decode step (memory stays at decode size;
        a one-shot prefill of 8 x 256 tokens made XLA materialize dequantized weights and ran out of
        HBM). Prompt processing time is not measured."""
        m = nnx.merge(gdef, state)
        B, T = tokens.shape
        not_valid = jnp.zeros((B, cache_size), bool)

        def body(p, carry):
            cache, _ = carry
            mask = gu.compute_attention_masks(p, cache_size, not_valid)
            logits, cache = m(jax.lax.dynamic_slice_in_dim(tokens, p, 1, 1), jnp.full((B, 1), p), cache, mask)
            return cache, logits[:, -1].astype(jnp.float32)

        cache, last = jax.lax.fori_loop(0, T, body, (cache, jnp.zeros((B, m.config.num_embed), jnp.float32)))
        return last, cache

    @functools.partial(jax.jit, static_argnames=("n",), donate_argnums=(1,))
    def steps(state, cache, tok, pos0, n):
        m = nnx.merge(gdef, state)
        B = tok.shape[0]
        not_valid = jnp.zeros((B, cache_size), bool)

        def body(i, carry):
            cache, tok, out = carry
            p = pos0 + i
            mask = gu.compute_attention_masks(p, cache_size, not_valid)
            logits, cache = m(tok[:, None], jnp.full((B, 1), p), cache, mask)
            nxt = jnp.argmax(logits[:, -1], -1).astype(jnp.int32)
            return cache, nxt, out.at[:, i].set(nxt)

        cache, tok, out = jax.lax.fori_loop(0, n, body, (cache, tok, jnp.zeros((B, n), jnp.int32)))
        return out, cache

    return state, prefill, steps


def bench_decode(model, batch, prompt_len, n_new, cache_size, reps=3, seed=0):
    """Median ms per decoded token over `reps` runs of n_new steps after a warm-up run; also the
    greedy tokens of the last run and the HBM in use."""
    state, prefill, steps = decode_fns(model, cache_size)
    rng = np.random.default_rng(seed)
    tokens = jnp.asarray(rng.integers(10, 50000, (batch, prompt_len)), jnp.int32)
    times, out = [], None
    for r in range(reps + 1):
        cache = model.init_cache(batch, cache_size, jnp.bfloat16)
        last, cache = prefill(state, tokens, cache)
        tok = jnp.argmax(last, -1).astype(jnp.int32)
        jax.block_until_ready(tok)
        t0 = time.perf_counter()
        out, cache = steps(state, cache, tok, prompt_len, n_new)
        jax.block_until_ready(out)
        if r:
            times.append((time.perf_counter() - t0) * 1e3 / n_new)
        del cache
    ms = dict(ms_per_token=float(np.median(times)), ms_runs=times)
    try:
        ms["hbm_in_use_GiB"] = jax.devices()[0].memory_stats()["bytes_in_use"] / 2**30
        ms["hbm_peak_GiB"] = jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**30
    except Exception:
        pass
    return ms, np.asarray(out)
