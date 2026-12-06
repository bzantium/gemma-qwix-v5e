"""Per-layer calibration capture for the layer-streamed harness (Part 2: GPTQ, AWQ, H5/H6 stats).

`capture_fn(model)` returns run(layer_index, state, x, positions, mask, valid) -> (y, stats), where
stats maps each linear type in the layer (q_einsum, kv_einsum or k_einsum, attn_vec_einsum,
gate_proj, up_proj, down_proj) to (sum of x^T x over valid tokens, float32 (K, K); sum of |x|, (K,);
token count). The inputs are recorded by wrapping the Einsum and nnx.Linear calls while the layer is
traced, so they are exactly what each weight multiplies, including attn_vec's (heads x head_dim)
input and down_proj's gelu(gate) * up.

`to_kn` / `from_kn` turn each weight into the (K, N) layout q/gptq_awq.py expects (contraction axis
first, flattened) and back.
"""
from __future__ import annotations
import contextlib
import jax, jax.numpy as jnp
from flax import nnx
from tunix.models.gemma4 import layers as glayers

from q.stream import LINEAR_RE, _check

TYPES = ("q_einsum", "kv_einsum", "k_einsum", "attn_vec_einsum", "gate_proj", "up_proj", "down_proj")


@contextlib.contextmanager
def _record(layer, valid, out, sample_every=0, with_xtx=True):
    """While active, every Einsum / nnx.Linear call inside `layer` adds its input statistics to out."""
    names = {}
    for path, m in layer.iter_modules():
        for p in path:
            if str(p) in TYPES:
                names[id(m)] = str(p)
    ein, lin = glayers.Einsum.__call__, nnx.Linear.__call__

    def add(m, x):
        t = names.get(id(m))
        if t is None:
            return
        B, T = valid.shape
        xf = x.astype(jnp.float32).reshape(B * T, -1) * valid.reshape(-1, 1).astype(jnp.float32)
        # full precision: on the TPU the default f32 matmul runs in bf16 passes
        xtx = (jnp.matmul(xf.T, xf, precision=jax.lax.Precision.HIGHEST) if with_xtx
               else jnp.zeros((1, 1), jnp.float32))   # RTN-based builds skip it
        out[t] = (xtx, jnp.sum(jnp.abs(xf), 0), jnp.sum(valid).astype(jnp.float32))
        if sample_every:
            out[t + "/sample"] = xf[::sample_every]

    def ein_call(self, x):
        add(self, x); return ein(self, x)

    def lin_call(self, x, *a, **k):
        add(self, x); return lin(self, x, *a, **k)

    glayers.Einsum.__call__, nnx.Linear.__call__ = ein_call, lin_call
    try:
        yield
    finally:
        glayers.Einsum.__call__, nnx.Linear.__call__ = ein, lin


def capture_fn(model, sample_every=0, with_xtx=True):
    """sample_every > 0 also returns stats[t + '/sample']: every k-th token's input rows (for AWQ).
    with_xtx=False skips the (K, K) x^T x (a placeholder is returned): RTN-based builds need only mean |x|."""
    _check(model)
    defs = [nnx.split(l)[0] for l in model.layers]
    fns = {}

    def run(i, st, x, positions, mask, valid):
        key = (model.layers[i].attn.attn_type, tuple((a.shape, str(a.dtype)) for a in jax.tree_util.tree_leaves(st)), x.shape)
        if key not in fns:
            gdef = defs[i]

            def f(st, x, positions, mask, valid):
                layer = nnx.merge(gdef, st)
                stats = {}
                with _record(layer, valid, stats, sample_every, with_xtx):
                    _, y, _ = layer(x, positions, None, mask)
                return y, stats
            fns[key] = jax.jit(f)
        return fns[key](st, x, positions, mask, valid)
    return run


def add_stats(acc, new):
    """Sum the (xtx, |x|, n) statistics; concatenate the '/sample' rows."""
    if acc is None:
        return dict(new)
    return {t: (jnp.concatenate([acc[t], new[t]]) if t.endswith("/sample") else
                tuple(a + b for a, b in zip(acc[t], new[t]))) for t in acc}


def hessian_of(stat):
    """(sum x^T x, sum |x|, n) -> H = 2 X^T X / n, the GPTQ Hessian; and the mean |x| per channel."""
    xtx, absx, n = stat
    return 2.0 * xtx / n, absx / n


def type_of(path):
    m = LINEAR_RE.search(path)
    return m.group(1) if m else None


def to_kn(w, t):
    """Weight of linear type t -> (K, N) with the contraction axis first."""
    if t in ("q_einsum", "k_einsum"):          # (N, D, H)
        return jnp.transpose(w, (1, 0, 2)).reshape(w.shape[1], -1)
    if t == "kv_einsum":                       # (2, K, D, H)
        return jnp.transpose(w, (2, 0, 1, 3)).reshape(w.shape[2], -1)
    if t == "attn_vec_einsum":                 # (N, H, D)
        return w.reshape(-1, w.shape[-1])
    return w                                   # nnx.Linear kernel (in, out)


def from_kn(w2, t, shape):
    if t in ("q_einsum", "k_einsum"):
        N, D, H = shape
        return jnp.transpose(w2.reshape(D, N, H), (1, 0, 2))
    if t == "kv_einsum":
        C, K, D, H = shape
        return jnp.transpose(w2.reshape(D, C, K, H), (1, 2, 0, 3))
    return w2.reshape(shape)
