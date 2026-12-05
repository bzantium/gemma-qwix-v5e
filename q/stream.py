"""Layer-streamed forward for a Gemma 4 model whose weights live on the host (CPU device).

Only one decoder layer's weights are on the accelerator at a time; all windows pass through
that layer before the next is loaded. `transform(path, w)` can replace each linear weight on
the way (fake quantization), so a 22 GiB bf16 12B can be evaluated on a 16 GiB chip in any
simulated format. Supports Gemma 4 layouts without per-layer inputs or KV sharing (12B, 31B).
"""
from __future__ import annotations
from typing import Callable
import re
import jax, jax.numpy as jnp
from flax import nnx

LINEAR_RE = re.compile(r"(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)")

# Contraction axis of each linear weight, from the Tunix einsum strings / nnx.Linear layout.
CONTRACT_AXIS = {"q_einsum": 1, "kv_einsum": 2, "k_einsum": 1, "attn_vec_einsum": (0, 1),
                 "gate_proj": 0, "up_proj": 0, "down_proj": 0}

def _check(model):
    if model.config.per_layer_input_dim > 0 or any(model.kv_cache_sharing_patterns[i] != i for i in range(len(model.layers))):
        raise NotImplementedError("per-layer inputs / KV sharing (E2B, E4B) are not streamed")

def transform_layer_state(state, transform):
    """Apply transform(path_str, array) to every linear weight in a layer's pure-dict state."""
    def f(path, x):
        s = "/".join(str(getattr(k, "key", k)) for k in path)
        return transform(s, x) if LINEAR_RE.search(s) else x
    return jax.tree_util.tree_map_with_path(f, state)

def stream_logits_fn(model, device, transform: Callable | None = None, top_k: int | None = None):
    """Returns run(tokens, positions, attn_mask) -> float32 logits, or with top_k:
    (top-k log-probs, their token ids, logsumexp). Weights of `model` stay where they are (host);
    each layer is copied to `device`, optionally transformed, used for all windows, then freed."""
    _check(model)
    layer_defs = [nnx.split(l) for l in model.layers]
    emb_def, emb_state = nnx.split(model.embedder)
    norm_def, norm_state = nnx.split(model.final_norm)
    cap = model.config.final_logit_softcap

    @jax.jit
    def embed(emb_state, tokens):
        return nnx.merge(emb_def, emb_state).encode(tokens)

    fns = {}
    def layer_fn(i, gdef, st):
        # Layers of the same attention type and shapes share one compiled program (GraphDef holds an
        # unhashable config, so it can't be a static jit argument).
        key = (model.layers[i].attn.attn_type, tuple((x.shape, str(x.dtype)) for x in jax.tree_util.tree_leaves(st)))
        if key not in fns:
            def f(state, x, positions, mask, gdef=gdef):
                _, y, _ = nnx.merge(gdef, state)(x, positions, None, mask)
                return y
            fns[key] = jax.jit(f)
        return fns[key]

    @jax.jit
    def head(emb_state, norm_state, x):
        emb = nnx.merge(emb_def, emb_state); norm = nnx.merge(norm_def, norm_state)
        logits = emb.decode(norm(x)).astype(jnp.float32)  # as Gemma4.compute_final_logits
        if cap is not None:
            logits = jnp.tanh(logits / cap) * cap
        if top_k is None:
            return logits
        lse = jax.nn.logsumexp(logits, -1)
        v, i = jax.lax.top_k(logits, top_k)
        return v - lse[..., None], i, lse

    emb_dev = jax.device_put(emb_state, device)
    norm_dev = jax.device_put(norm_state, device)

    def run(tokens, positions, mask):
        x = embed(emb_dev, jax.device_put(tokens, device))
        positions = jax.device_put(positions, device); mask = jax.device_put(mask, device)
        for i, (gdef, st) in enumerate(layer_defs):
            st_dev = jax.device_put(st, device)
            if transform is not None:
                st_dev = transform_layer_state(st_dev, transform)
            x = layer_fn(i, gdef, st_dev)(st_dev, x, positions, mask)
            del st_dev
        return head(emb_dev, norm_dev, x)
    return run
