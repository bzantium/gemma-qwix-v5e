"""q/decode.py on a tiny random Gemma 4 (12B layout, shapes kept kernel-friendly), CPU, interpret mode."""
import dataclasses, sys, os
import jax, jax.numpy as jnp, numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
tunix = pytest.importorskip("tunix")
from flax import nnx
from tunix.models.gemma4 import model as ml
from tunix.sft import utils as su
from q import decode as dq


def tiny(ring=False):
    cfg = dataclasses.replace(ml.ModelConfig.gemma4_12b(), num_layers=6, num_embed=512, embed_dim=256,
                              hidden_dim=512, num_heads=4, num_kv_heads=2, head_dim=128, sliding_window_size=8,
                              vision_encoder=None, audio_encoder=None, dtype=jnp.bfloat16, param_dtype=jnp.float32,
                              use_sliding_window_kv_cache=ring)
    return ml.Gemma4(cfg, rngs=nnx.Rngs(params=0), text_only=True)


def logits(m, t):
    mask = jnp.ones_like(t, dtype=jnp.bool_)
    return m(t, su.build_positions_from_mask(mask), None, su.make_causal_attn_mask(mask))[0].astype(jnp.float32)


T = jax.random.randint(jax.random.key(3), (2, 12), 0, 512)


def rel(a, b):
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def test_bf16_matches_the_model():
    ref = logits(tiny(), T)
    m = tiny(); dq.quantize_model(m, "bf16")
    assert rel(logits(m, T), ref) < 2e-2


@pytest.mark.parametrize("K", [256, 3840])
def test_online_rotation_is_exact_per_matmul(K):
    """(x R)(R W) = x W up to bf16 rounding (a random tiny model amplifies any rounding through its
    layers, so the check is per matmul)."""
    w = jax.random.normal(jax.random.key(1), (K, 512), jnp.float32) / np.sqrt(K)
    x = jax.random.normal(jax.random.key(2), (4, K), jnp.float32).astype(jnp.bfloat16)
    y0 = dq.qmatmul(dq.make_qw(w, "gate_proj", "bf16"), x).astype(jnp.float32)
    y1 = dq.qmatmul(dq.make_qw(w, "gate_proj", "bf16", had=True), x).astype(jnp.float32)
    assert rel(y1, y0) < 1e-2


@pytest.mark.parametrize("had", [False, True])
def test_kernel_equals_xla_path(had):
    a = tiny(); dq.quantize_model(a, "g128x", had=had)
    b = tiny(); dq.quantize_model(b, "k128", had=had)
    la, lb = logits(a, T), logits(b, T)
    assert rel(lb, la) < 0.1      # bf16 rounding differences grow through a random model's layers
    assert float(jnp.mean(jnp.argmax(la, -1) == jnp.argmax(lb, -1))) > 0.9


@pytest.mark.parametrize("kind", ["k128", "kpc", "k32"])
@pytest.mark.parametrize("had", [False, True])
def test_kernel_per_matmul(kind, had):
    K, N = 1024, 1024
    w = jax.random.normal(jax.random.key(1), (K, N), jnp.float32) / np.sqrt(K)
    x = jax.random.normal(jax.random.key(2), (3, K), jnp.float32).astype(jnp.bfloat16)
    ref = "g128x" if kind == "k128" else None
    yk = dq.qmatmul(dq.make_qw(w, "gate_proj", kind, had=had), x).astype(jnp.float32)
    y0 = dq.qmatmul(dq.make_qw(w, "gate_proj", "bf16"), x).astype(jnp.float32)
    assert rel(yk, y0) < 0.15          # int4 quantization error vs the bf16 weight
    if ref:
        yx = dq.qmatmul(dq.make_qw(w, "gate_proj", ref, had=had), x).astype(jnp.float32)
        assert rel(yk, yx) < 1e-2      # same codes: kernel == XLA path up to rounding


@pytest.mark.parametrize("variant", [("bd", False), ("bd", True), ("deq", False), ("deq", True)])
def test_xla_g128_paths_agree(variant, monkeypatch):
    """Every XLA int4 g128 path the whole-model baseline can pick (XLA_BEST: per-block dot or
    dequantize, batch padded to 8 or not) gives the same output as the kernel on the same codes."""
    K, N = 1024, 1024
    monkeypatch.setitem(dq.XLA_BEST, (K, N), variant)
    w = jax.random.normal(jax.random.key(1), (K, N), jnp.float32) / np.sqrt(K)
    x = jax.random.normal(jax.random.key(2), (3, K), jnp.float32).astype(jnp.bfloat16)
    yx = dq.qmatmul(dq.make_qw(w, "gate_proj", "g128x"), x).astype(jnp.float32)
    yk = dq.qmatmul(dq.make_qw(w, "gate_proj", "k128"), x).astype(jnp.float32)
    assert yx.shape == (3, N)
    assert rel(yx, yk) < 1e-2


@pytest.mark.parametrize("kind", ["int8pc", "int4pc", "k32", "kpc"])
def test_other_kinds_run(kind):
    m = tiny(); nb = dq.quantize_model(m, kind)
    assert np.isfinite(np.asarray(logits(m, T))).all() and sum(nb.values()) > 0


@pytest.mark.parametrize("ring", [False, True])
def test_decode_loop_matches_recompute(ring):
    m = tiny(ring); dq.quantize_model(m, "bf16")
    state, prefill, steps = dq.decode_fns(m, cache_size=32)
    cache = m.init_cache(2, 32, jnp.bfloat16)
    last, cache = prefill(state, T, cache)
    tok = jnp.argmax(last, -1).astype(jnp.int32)
    out, _ = steps(state, cache, tok, T.shape[1], 6)
    seq = jnp.concatenate([T, tok[:, None], out[:, :-1]], 1)
    want = jnp.argmax(logits(m, seq)[:, T.shape[1]:], -1)
    assert float(jnp.mean(want == out)) >= 0.9, (want, out)


def test_rebuild_from_one_host_state():
    """Each build gets its own variables: quantizing one model must not change the host state."""
    gdef, st = nnx.split(tiny())
    a = nnx.merge(gdef, st, copy=True); dq.quantize_model(a, "int8pc")
    b = nnx.merge(gdef, st, copy=True); dq.quantize_model(b, "k128")
    assert np.isfinite(np.asarray(logits(b, T))).all()
