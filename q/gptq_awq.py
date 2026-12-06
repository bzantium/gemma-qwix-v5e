"""GPTQ and AWQ for the layer-streamed harness, on the q/grid.py formats (Part 2, L1).

qwix ships both (qwix.contrib.gptq / awq), but as shipped they do not fit this harness: qwix GPTQ
fails on bf16 weights and has no synthetic qtypes (MXFP4, NF4), and qwix AWQ loads its scales only
into Linen models (docs/upstream.md). Both algorithms are per layer, so they are written here on a
(K, N) weight with contraction axis 0 (y = x @ W), with the group parameters chosen by the same
rule as the RTN rows (q/grid.py: per-block clip / scale search, best squared error). Checked against
qwix's gptq_core on int4 with float32 weights (tests/test_gptq_awq.py) and, on Gemma 3 270M, against
a PyTorch reference (plan P2-7).

GPTQ (Frantar et al. 2022): rows of W (input channels) are quantized in order; each row's error is
spread over the rows not yet quantized through the inverse Hessian H^-1, H = 2 X^T X / n. A block's
scale is fixed when the GPTQ pass reaches its first row, from the error-updated weights, as in the
reference implementation.

AWQ (Lin et al. 2023): per input group (tensors that share an input, e.g. q/k/v or gate/up), a
channel scale s = act_mean^alpha, alpha on a grid, picked by the output error on calibration
inputs; the weight becomes diag(1/s) Q(diag(s) W). Folding 1/s into the previous op (RMSNorm weight,
v or up projection) is exact in real arithmetic, so in this fake-quant harness the folded weight is
used directly; the activations stay bf16 (the rounding of x / s is not simulated).
"""
import functools

import jax
import jax.numpy as jnp

from q.grid import CLIPS, EMAX, QMAX, _round_elem, _round_scale, parse


def tensor_gmax(W, name):
    """The per-tensor factor q.grid.fq2 uses for two-level (E4M3) scales, from the whole (K, N) W."""
    elem, b, _ = parse(name)
    wb = W.reshape(W.shape[0] // b, b, -1)
    if elem == "int4a":
        return jnp.max(jnp.max(wb, axis=1) - jnp.min(wb, axis=1)) / 15.0
    return jnp.max(jnp.abs(wb)) / QMAX[elem]


def block_params(wb, name, clip_search=True, gmax=None):
    """Per-block (scale, zero) for wb of shape (G, b, N), chosen like q.grid.fq2 (best squared
    error over the same candidates). zero is None except for int4a. gmax: the per-tensor factor
    for E4M3 scales (from the whole tensor; defaults to wb's own)."""
    elem, _, scale = parse(name)
    if elem == "int4a":
        lo = jnp.min(wb, axis=1, keepdims=True); hi = jnp.max(wb, axis=1, keepdims=True)
        gmax = jnp.max(hi - lo) / 15.0 if gmax is None else gmax
        cands = []
        for c in (CLIPS if clip_search else (1.0,)):
            s = _round_scale(c * (hi - lo) / 15.0, scale, gmax)
            s = jnp.where(s == 0, 1.0, s)
            cands.append((s, jnp.clip(jnp.round(-c * lo / s), 0, 15)))
    else:
        amax = jnp.max(jnp.abs(wb), axis=1, keepdims=True)
        gmax = jnp.max(amax) / QMAX[elem] if gmax is None else gmax
        if scale == "e8m0":
            e = jnp.ceil(jnp.log2(jnp.maximum(amax / QMAX[elem], 1e-30)))
            ss = [jnp.exp2(e - k) for k in ((0, 1, 2) if clip_search else (0,))]
        elif scale == "e8m0ocp":
            ss = [jnp.exp2(jnp.floor(jnp.log2(jnp.maximum(amax, 1e-30))) - EMAX[elem])]
        else:
            ss = [_round_scale(c * amax / QMAX[elem], scale, gmax) for c in (CLIPS if clip_search else (1.0,))]
        cands = [(jnp.where(s == 0, 1.0, s), None) for s in ss]
    best_s, best_z, best_err = None, None, None
    for s, z in cands:
        err = jnp.sum((dequant(wb, s, z, elem) - wb) ** 2, axis=1, keepdims=True)
        if best_s is None:
            best_s, best_z, best_err = s, z, err
        else:
            take = err < best_err
            best_s = jnp.where(take, s, best_s)
            best_z = None if z is None else jnp.where(take, z, best_z)
            best_err = jnp.minimum(err, best_err)
    return best_s, best_z


def dequant(x, s, z, elem):
    """Round x on the element grid with scale s (and zero z for int4a), return dequantized."""
    if elem == "int4a":
        return (jnp.clip(jnp.round(x / s) + z, 0, 15) - z) * s
    return _round_elem(x / s, elem) * s


def _hinv_upper(H, percdamp):
    K = H.shape[0]
    d = jnp.diag(H)
    dead = d == 0
    H = jnp.where(dead[:, None] & dead[None, :] & jnp.eye(K, dtype=bool), 1.0, H)
    H = H + jnp.eye(K) * (percdamp * jnp.mean(d))
    L = jnp.linalg.cholesky(H)
    Hinv = jax.scipy.linalg.cho_solve((L, True), jnp.eye(K))
    return jnp.linalg.cholesky(Hinv, upper=True), dead


_hinv_jit = jax.jit(_hinv_upper)


def hinv_upper(H, percdamp=0.01, device=None):
    """Upper Cholesky factor of the damped inverse Hessian, and the dead-input mask. On TPU, XLA's
    Cholesky and triangular solve need about 16 K x K float32 temporaries (54.8 GB at K = 15360,
    down_proj; 1.1 GB at K = 4096), so large K goes to the host CPU, where XLA calls LAPACK.
    device: where to compute it (default: the host CPU when K > 4096, else H's device)."""
    H = jnp.asarray(H, jnp.float32)
    if device is None and H.shape[0] > 4096:
        device = jax.devices("cpu")[0]
    if device is None:
        return _hinv_jit(H, percdamp)
    with jax.default_device(device):
        U, dead = _hinv_jit(jax.device_put(H, device), percdamp)
    return U, dead


@functools.partial(jax.jit, static_argnames=("name", "blocksize", "clip_search"))
def gptq_core(W, U, dead, name, blocksize=128, clip_search=True):
    """GPTQ sweep with a precomputed U = hinv_upper(H). W: (K, N) -> dequantized (K, N) float32."""
    elem, b, _ = parse(name)
    K, N = W.shape
    assert K % blocksize == 0 and blocksize % b == 0, (K, blocksize, b)
    W = jnp.where(dead[:, None], 0.0, W.astype(jnp.float32))
    gmax = tensor_gmax(W, name)
    out = jnp.zeros_like(W)

    def one_block(i1, carry):
        W, out = carry
        Wb = jax.lax.dynamic_slice(W, (i1, 0), (blocksize, N))
        Ub = jax.lax.dynamic_slice(U, (i1, i1), (blocksize, blocksize))
        Err = jnp.zeros_like(Wb)
        Qb = jnp.zeros_like(Wb)
        for g0 in range(0, blocksize, b):  # each format block: fix its scale, then GPTQ its rows
            s, z = block_params(Wb[g0:g0 + b][None], name, clip_search, gmax)
            s, z = s[0], None if z is None else z[0]   # (1, N)

            def row(i, st):
                Wb, Qb, Err = st
                w = Wb[i]
                d = Ub[i, i]
                q = dequant(w[None], s, z, elem)[0]
                e = (w - q) / d
                Wb = Wb - jnp.where(jnp.arange(blocksize)[:, None] > i, jnp.outer(Ub[i], e), 0.0)
                return Wb, Qb.at[i].set(q), Err.at[i].set(e)

            Wb, Qb, Err = jax.lax.fori_loop(g0, g0 + b, row, (Wb, Qb, Err))
        out = jax.lax.dynamic_update_slice(out, Qb, (i1, 0))
        rest = jax.lax.dynamic_slice(U, (i1, 0), (blocksize, K))       # rows of U for this block
        mask = (jnp.arange(K) >= i1 + blocksize)[:, None]
        W = W - jnp.where(mask, rest.T @ Err, 0.0)
        return W, out

    def body(k, carry):
        return one_block(k * blocksize, carry)

    W, out = jax.lax.fori_loop(0, K // blocksize, body, (W, out))
    return out


def gptq(W, H, name, blocksize=128, percdamp=0.01, clip_search=True, hinv=None):
    """W: (K, N), H: (K, K) -> dequantized (K, N) float32. hinv: a precomputed (U, dead) to reuse
    across formats for the same H."""
    U, dead = hinv if hinv is not None else hinv_upper(H, percdamp)
    dev = W.devices().pop() if hasattr(W, "devices") else jax.devices()[0]
    U, dead = jax.device_put(U, dev), jax.device_put(dead, dev)
    return gptq_core(W, U, dead, name, blocksize=blocksize, clip_search=clip_search)


def hessian(X):
    """X: (n, K) calibration inputs -> H = 2 X^T X / n in float32."""
    X = X.astype(jnp.float32)
    return 2.0 * X.T @ X / X.shape[0]


def awq(Ws, X, name, grid=20, fq=None):
    """AWQ for tensors sharing one input. Ws: list of (K, N_i) float32, X: (n, K) calibration inputs.
    Returns (list of folded dequantized weights diag(1/s) Q(diag(s) W), alpha)."""
    from q.grid import fq2
    fq = fq or (lambda w: fq2(w, name))
    X = X.astype(jnp.float32)
    act = jnp.mean(jnp.abs(X), axis=0)
    ref = [X @ W for W in Ws]
    best = (None, jnp.inf, None)
    for a in range(grid):
        alpha = a / grid
        s = jnp.maximum(act ** alpha, 1e-4)
        s = s / jnp.sqrt(jnp.max(s) * jnp.min(s))
        Wq = [fq(W * s[:, None]) / s[:, None] for W in Ws]
        loss = sum(jnp.mean((X @ w - r) ** 2) for w, r in zip(Wq, ref))
        if float(loss) < float(best[1]):
            best = (Wq, loss, alpha)
    return best[0], best[2]
