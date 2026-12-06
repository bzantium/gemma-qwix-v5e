"""L1 checks for q/gptq_awq.py on small matrices (CPU, seconds)."""
import jax, jax.numpy as jnp, numpy as np
import pytest

from q.grid import fq2
from q.gptq_awq import awq, gptq, hessian


def data(K=256, N=64, n=512, seed=0):
    r = np.random.default_rng(seed)
    W = r.standard_normal((K, N)).astype(np.float32) * 0.05
    mix = r.standard_normal((K, K)).astype(np.float32) / np.sqrt(K)
    X = r.standard_normal((n, K)).astype(np.float32) @ mix + 0.3 * r.standard_normal((n, K)).astype(np.float32)
    X[:, :4] *= 20.0  # a few outlier channels, as in real activations
    return jnp.asarray(W), jnp.asarray(X)


@pytest.mark.parametrize("name", ["g:int4/32/bf16", "g:int4a/128/bf16", "g:e2m1/32/e8m0ocp", "g:e2m1/16/e4m3",
                                  "g:int4a/0/bf16"])
def test_identity_hessian_is_rtn(name):
    W, _ = data()
    out = gptq(W, jnp.eye(W.shape[0]), name, clip_search=False, percdamp=0.0)
    np.testing.assert_allclose(np.asarray(out), np.asarray(fq2(W, name, clip_search=False)), atol=1e-6)


@pytest.mark.parametrize("name", ["g:int4a/128/bf16", "g:e2m1/32/e8m0ocp", "g:int4/32/bf16", "g:int4a/0/bf16"])
def test_gptq_beats_rtn_on_output_error(name):
    W, X = data()
    H = hessian(X)
    e_rtn = float(jnp.mean((X @ fq2(W, name) - X @ W) ** 2))
    e_gptq = float(jnp.mean((X @ gptq(W, H, name) - X @ W) ** 2))
    assert e_gptq < 0.8 * e_rtn, (e_gptq, e_rtn)


def test_matches_qwix_gptq_int4_fp32():
    """qwix gptq_core on float32 weights (its bf16 path fails, docs/upstream.md), symmetric int4,
    group 32, absmax: our gptq with the same rule (no clip search) lands within scale rounding."""
    from qwix._src.core import qarray
    from qwix.contrib import gptq_core
    W, X = data()
    H = hessian(X)
    how = qarray.HowToQuantize(qtype=jnp.int4, channelwise_axes=[0], tiled_axes={1: 32})
    qa, _ = gptq_core.quantize_weight(W.T, H, how)
    ref = np.asarray(qarray.dequantize(qa), np.float32).T
    ours = np.asarray(gptq(W, H, "g:int4/32/bf16", clip_search=False))
    e = lambda w: float(jnp.mean((X @ jnp.asarray(w) - X @ W) ** 2))
    assert abs(e(ours) - e(ref)) / e(ref) < 0.15, (e(ours), e(ref))


def test_awq_not_worse_than_rtn():
    W, X = data()
    name = "g:int4a/128/bf16"
    (wq,), alpha = awq([W], X, name)
    e_awq = float(jnp.mean((X @ wq - X @ W) ** 2))
    e_rtn = float(jnp.mean((X @ fq2(W, name) - X @ W) ** 2))
    assert e_awq <= e_rtn * 1.0001 and 0.0 <= alpha < 1.0


@pytest.mark.parametrize("name", ["g:int4/32/bf16", "g:int4a/128/bf16", "g:e2m1/32/e8m0ocp", "g:e2m1/16/e4m3", "g:int4a/0/bf16"])
def test_rtn_kn_equals_fq2_and_codes_roundtrip(name):
    from q.gptq_awq import from_half_codes, half_codes, rtn_kn
    from q.grid import parse
    W, X = data()
    out, S = rtn_kn(W, name)
    np.testing.assert_allclose(np.asarray(out), np.asarray(fq2(W, name)), rtol=1e-6, atol=0)  # 1 ulp: E4M3 scales carry an fp32 factor
    b = parse(name)[1]
    c = half_codes(out, S, b)
    np.testing.assert_array_equal(np.asarray(from_half_codes(c, S, b)), np.asarray(out))
    g, Sg = gptq(W, hessian(X), name, scales=True)
    np.testing.assert_array_equal(np.asarray(from_half_codes(half_codes(g, Sg, b), Sg, b)), np.asarray(g))


def test_rot_k_is_own_inverse_and_block_size():
    from q.gptq_awq import had_block, rot_k
    assert had_block(3840) == 256 and had_block(15360) == 1024 and had_block(4096) == 1024
    W = jax.random.normal(jax.random.PRNGKey(0), (768, 5))
    np.testing.assert_allclose(np.asarray(rot_k(rot_k(W, 256), 256)), np.asarray(W), atol=1e-5)


def test_keep_rows_exact_and_out_of_scales():
    from q.gptq_awq import rtn_kn, rtn_kn_keep
    W = jax.random.normal(jax.random.PRNGKey(1), (256, 8))
    W = W.at[3].mul(50.0)   # one big row: kept, so it must not inflate its block's scale
    keep = jnp.zeros((256,), bool).at[3].set(True)
    out, S = rtn_kn_keep(W, keep, "g:int4a/128/bf16")
    np.testing.assert_array_equal(np.asarray(out[3]), np.asarray(W[3]))
    out0, _ = rtn_kn(W, "g:int4a/128/bf16")
    err = lambda o: float(jnp.sum((jnp.delete(o, 3, 0) - jnp.delete(W, 3, 0)) ** 2))
    assert err(out) < err(out0)
    X = jax.random.normal(jax.random.PRNGKey(2), (512, 256))
    g, _ = gptq(W, hessian(X), "g:int4a/128/bf16", scales=True, keep=keep)
    assert np.isfinite(np.asarray(g)).all()
