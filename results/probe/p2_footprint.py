"""P2: abstract weight footprint of Gemma 4 text-only models under qwix PTQ rules (no download, CPU).

Builds each model with nnx.eval_shape, applies qwix.quantize_model(PtqProvider) abstractly and sums
the bytes of every param leaf as JAX dtypes report them (int4 counted at its itemsize, see the
packed column for 0.5 byte per int4 element). Linear layers only (attention einsums, MLP, MoE
experts); the embedding table stays bf16.
"""
import dataclasses, json, sys
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
import qwix
from tunix.models.gemma4 import model as ml

LINEAR = r".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj|per_layer_model_projection|per_layer_input_gate|per_layer_projection).*"
SCHEMES = {
    "bf16": None,
    "int8_w": dict(weight_qtype="int8"),
    "int4_w": dict(weight_qtype="int4"),
    "int4_w_g128": dict(weight_qtype="int4", tile_size=128),
}

def footprint(cfg, scheme):
    def build():
        m = ml.Gemma4(cfg, rngs=nnx.Rngs(params=0), text_only=True)
        if scheme is None:
            return m
        rules = [qwix.QuantizationRule(module_path=LINEAR, **scheme)]
        return qwix.quantize_model(m, qwix.PtqProvider(rules), **m.get_model_input())
    m = nnx.eval_shape(build)
    leaves = jax.tree_util.tree_leaves(nnx.state(m))
    tot = packed = 0
    by_dtype = {}
    for v in leaves:
        if not hasattr(v, "shape"):
            continue
        dt = jnp.dtype(v.dtype)
        n = int(np.prod(v.shape))
        b = n * dt.itemsize
        tot += b
        packed += n // 2 if dt.name == "int4" else b
        by_dtype[dt.name] = by_dtype.get(dt.name, 0) + b
    return dict(bytes=tot, bytes_int4_packed=packed, by_dtype=by_dtype)

out = {}
for name in sys.argv[1:] or ["gemma4_e2b", "gemma4_e4b", "gemma4_12b", "gemma4_26b_a4b", "gemma4_31b"]:
    cfg = dataclasses.replace(getattr(ml.ModelConfig, name)(), vision_encoder=None, audio_encoder=None,
                              dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    for s, kw in SCHEMES.items():
        try:
            r = footprint(cfg, kw)
        except Exception as e:  # keep failures as data
            r = dict(error=f"{type(e).__name__}: {e}"[:400])
        out[f"{name}/{s}"] = r
        print(name, s, {k: (round(v / 2**30, 2) if isinstance(v, int) else v) for k, v in r.items() if k != "by_dtype"}, flush=True)
print(json.dumps(dict(versions=dict(jax=jax.__version__, qwix=qwix.__version__), results=out), indent=1),
      file=open("p2_footprint.json", "w"))
