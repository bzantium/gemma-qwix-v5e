"""Layer-streamed forward == normal forward on a tiny random Gemma 4 (12B layout), CPU."""
import dataclasses, sys, os
import jax, jax.numpy as jnp, numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
tunix = pytest.importorskip("tunix")
from flax import nnx
from tunix.models.gemma4 import model as ml
from tunix.sft import utils as su
from q.stream import stream_logits_fn, transform_layer_state

def tiny():
    cfg = dataclasses.replace(ml.ModelConfig.gemma4_12b(), num_layers=6, num_embed=512, embed_dim=128,
                              hidden_dim=256, num_heads=4, num_kv_heads=2, head_dim=64, sliding_window_size=8,
                              vision_encoder=None, audio_encoder=None, dtype=jnp.float32, param_dtype=jnp.float32)
    return ml.Gemma4(cfg, rngs=nnx.Rngs(params=0), text_only=True)

def test_stream_equals_forward():
    m = tiny()
    t = jax.random.randint(jax.random.key(3), (2, 24), 0, 512)
    mask = jnp.ones_like(t, dtype=jnp.bool_)
    a, p = su.make_causal_attn_mask(mask), su.build_positions_from_mask(mask)
    ref = m(t, p, None, a)[0].astype(jnp.float32)
    got = stream_logits_fn(m, jax.devices()[0])(t, p, a)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-4, atol=1e-4)
    lp, idx, lse = stream_logits_fn(m, jax.devices()[0], top_k=8)(t, p, a)
    np.testing.assert_array_equal(np.asarray(idx[..., 0]), np.asarray(jnp.argmax(ref, -1)))

def test_transform_hits_only_linears():
    m = tiny()
    st = nnx.state(m.layers[0]).to_pure_dict()
    seen = []
    transform_layer_state(st, lambda s, w: (seen.append(s), w)[1])
    assert seen and all(any(k in s for k in ["einsum", "proj"]) for s in seen)
    assert not any("norm" in s for s in seen)
