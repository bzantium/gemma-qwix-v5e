"""P1b: CPU sanity of the qwix PTQ path on a tiny random Gemma 4 (12B layout, 2 layers, small dims).

Checks that quantize_params fills an abstract PTQ model built from the Tunix NNX Gemma 4, that the
forward runs, which leaf dtypes come out, and the logit error vs the float model per scheme.
"""
import dataclasses, json
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
import qwix
from tunix.models.gemma4 import model as ml

cfg = dataclasses.replace(ml.ModelConfig.gemma4_12b(), num_layers=6, num_embed=512, embed_dim=256,
                          hidden_dim=1024, num_heads=4, num_kv_heads=2, head_dim=128,
                          vision_encoder=None, audio_encoder=None, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
LINEAR = r".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj).*"
m = ml.Gemma4(cfg, rngs=nnx.Rngs(params=0), text_only=True)
inp = m.get_model_input()
ref = m(**inp)[0].astype(jnp.float32)
fp = nnx.state(m, nnx.Param).to_pure_dict()
out = {}
for name, kw in {"int8_w": dict(weight_qtype="int8"), "int4_w": dict(weight_qtype="int4"),
                 "int4_w_g128": dict(weight_qtype="int4", tile_size=128),
                 "w8a8": dict(weight_qtype="int8", act_qtype="int8")}.items():
    rules = [qwix.QuantizationRule(module_path=LINEAR, **kw)]
    def build():
        mm = ml.Gemma4(cfg, rngs=nnx.Rngs(params=0), text_only=True)
        return qwix.quantize_model(mm, qwix.PtqProvider(rules), **mm.get_model_input())
    q = nnx.eval_shape(build)
    nnx.update(q, qwix.quantize_params(fp, q))
    y = q(**inp)[0].astype(jnp.float32)
    leaves = [x for x in jax.tree_util.tree_leaves(nnx.state(q)) if hasattr(x, "dtype")]
    out[name] = dict(rel_err=float(jnp.linalg.norm(y - ref) / jnp.linalg.norm(ref)),
                     dtypes=sorted({str(x.dtype) for x in leaves}),
                     int4_leaf_nbytes_per_elem=[float(x.nbytes / x.size) for x in leaves if str(x.dtype) == "int4"][:1])
    print(name, out[name], flush=True)
json.dump(dict(jax=jax.__version__, qwix=qwix.__version__, results=out), open("p1b_cpu_sanity.json", "w"), indent=1)
