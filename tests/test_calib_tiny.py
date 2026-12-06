"""Calibration capture on a tiny random Gemma 4 (12B layout), CPU: exact inputs, then GPTQ per layer."""
import dataclasses, os, sys
import jax, jax.numpy as jnp, numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("tunix")
from flax import nnx
from tunix.models.gemma4 import model as ml
from tunix.sft import utils as su
from q.calib import capture_fn, from_kn, hessian_of, to_kn, type_of, TYPES
from q.gptq_awq import gptq
from q.grid import fake_quant_grid
from q.stream import CONTRACT_AXIS


def tiny():
    cfg = dataclasses.replace(ml.ModelConfig.gemma4_12b(), num_layers=6, num_embed=512, embed_dim=128,
                              hidden_dim=256, num_heads=4, num_kv_heads=2, head_dim=64, sliding_window_size=8,
                              vision_encoder=None, audio_encoder=None, dtype=jnp.float32, param_dtype=jnp.float32)
    return ml.Gemma4(cfg, rngs=nnx.Rngs(params=0), text_only=True)


def inputs(m, B=2, T=24, seed=3):
    t = jax.random.randint(jax.random.key(seed), (B, T), 0, 512)
    valid = jnp.ones((B, T), bool).at[1, 18:].set(False)
    x = m.embedder.encode(t)
    return x, su.build_positions_from_mask(valid), su.make_causal_attn_mask(valid), valid


def test_capture_is_exact():
    m = tiny(); x, p, a, valid = inputs(m)
    run = capture_fn(m)
    st = nnx.state(m.layers[0])
    y, stats = run(0, st, x, p, a, valid)
    _, ref, _ = m.layers[0](x, p, None, a)
    np.testing.assert_allclose(np.asarray(y), np.asarray(ref), rtol=1e-5, atol=1e-5)  # forward unchanged
    seen = set(stats)
    assert {"q_einsum", "attn_vec_einsum", "gate_proj", "up_proj", "down_proj"} <= seen
    assert ("kv_einsum" in seen) != ("k_einsum" in seen)
    # q_einsum input is pre_attention_norm(x), over valid tokens only
    n = m.layers[0].pre_attention_norm(x).astype(jnp.float32)[np.asarray(valid)]
    xtx, absx, cnt = stats["q_einsum"]
    np.testing.assert_allclose(np.asarray(xtx), np.asarray(n.T @ n), rtol=1e-4, atol=1e-4)
    assert float(cnt) == float(valid.sum())
    # shapes: K matches each weight's contraction size
    pure = st.to_pure_dict()
    for path, w in jax.tree_util.tree_leaves_with_path(pure):
        s = "/".join(str(getattr(k, "key", k)) for k in path); t = type_of(s)
        if t in stats:
            assert to_kn(w, t).shape[0] == stats[t][0].shape[0], (t, w.shape)
            np.testing.assert_array_equal(np.asarray(from_kn(to_kn(w, t), t, w.shape)), np.asarray(w))


def test_layerwise_gptq_beats_rtn():
    """Sequential GPTQ over all 6 layers (int4 g32): final hidden state closer to bf16 than RTN."""
    m = tiny(); x0, p, a, valid = inputs(m, B=4, T=32)
    run = capture_fn(m); name = "g:int4/32/bf16"
    def fwd(transform):
        x, xr = x0, x0
        for i, l in enumerate(m.layers):
            st = nnx.state(l)
            xr = l(xr, p, None, a)[1]                          # reference, full precision
            _, stats = run(i, st, x, p, a, valid)              # stats on the quantized prefix
            pure = st.to_pure_dict()
            def f(path, w):
                s = "/".join(str(getattr(k, "key", k)) for k in path); t = type_of(s)
                return w if t is None else transform(w, t, stats[t])
            q = jax.tree_util.tree_map_with_path(f, pure)
            st2 = nnx.state(l); st2.replace_by_pure_dict(q)
            x = run(i, st2, x, p, a, valid)[0]
        v = np.asarray(valid)
        return float(jnp.mean((x - xr)[v] ** 2))
    e_rtn = fwd(lambda w, t, s: fake_quant_grid(w, name, CONTRACT_AXIS[t]))
    e_gptq = fwd(lambda w, t, s: from_kn(gptq(to_kn(w, t), hessian_of(s)[0], name, blocksize=64), t, w.shape))
    print(f"layerwise final-hidden MSE: rtn={e_rtn:.3e} gptq={e_gptq:.3e}")
    assert e_gptq < 0.85 * e_rtn, (e_gptq, e_rtn)
