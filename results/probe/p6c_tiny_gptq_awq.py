"""P6c: the P6 failures on a tiny random Gemma 3 layout (memory-light, < 1 GB): does qwix GPTQ run
when the float weights are cast to fp32, and does AWQ load into NNX? Relative output error vs the
float model on held-out random tokens, RTN vs GPTQ vs AWQ, int4 per-channel. Not a quality result.
"""
import dataclasses, json, traceback
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
import qwix
from qwix.contrib import gptq, awq
from tunix.models.gemma3 import model as ml
from tunix.sft import utils as su

cfg = dataclasses.replace(ml.ModelConfig.gemma3_270m_it(), num_layers=2, num_embed=1024)
LINEAR = r".*(q_einsum|kv_einsum|qkv_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj).*"
model = ml.Gemma3(cfg, rngs=nnx.Rngs(params=0))
def batch(seed, n=4, T=64):
    t = jax.random.randint(jax.random.key(seed), (n, T), 0, cfg.num_embed)
    m = jnp.ones_like(t, dtype=jnp.bool_)
    return t, su.build_positions_from_mask(m), su.make_causal_attn_mask(m)
cal, ev = batch(1), batch(2)
ref = model(*ev[:2], None, ev[2])[0].astype(jnp.float32)
fp = nnx.state(model, nnx.Param).to_pure_dict()
fp32 = jax.tree.map(lambda x: x.astype(jnp.float32), fp)
inp = model.get_model_input()
def abstract(p):
    return nnx.eval_shape(lambda: qwix.quantize_model(ml.Gemma3(cfg, rngs=nnx.Rngs(params=0)), p, **inp))
def err(q):
    y = q(*ev[:2], None, ev[2])[0].astype(jnp.float32)
    return float(jnp.linalg.norm(y - ref) / jnp.linalg.norm(ref))
def stats(p):
    c = qwix.quantize_model(model, p, **inp); c(*cal[:2], None, cal[2])
    return nnx.to_pure_dict(nnx.state(c, qwix.QuantStat))
kw = dict(weight_qtype="int4")
res = {}
def run(name, f):
    try: res[name] = dict(rel_err=f())
    except Exception as e: traceback.print_exc(); res[name] = dict(error=f"{type(e).__name__}: {e}"[:300])
    print(name, res[name], flush=True)
def rtn():
    q = abstract(qwix.PtqProvider([qwix.QuantizationRule(module_path=LINEAR, **kw)])); nnx.update(q, qwix.quantize_params(fp, q)); return err(q)
def g(params):
    r = [gptq.GptqRule(module_path=LINEAR, **kw)]; s = stats(gptq.GptqCalibrationProvider(r))
    q = abstract(qwix.PtqProvider(r)); nnx.update(q, gptq.quantize_params(params, q, s)); return err(q)
def a():
    r = [awq.AwqRule(module_path=LINEAR, **kw)]; s = stats(awq.AwqCalibrationProvider(r))
    p = awq.quantize_params(fp, abstract(qwix.PtqProvider(r)), s)
    qi = abstract(awq.AwqInferenceProvider(r)); nnx.update(qi, p); return err(qi)
run("rtn_int4", rtn); run("gptq_int4_bf16_weights", lambda: g(fp)); run("gptq_int4_fp32_weights", lambda: g(fp32)); run("awq_int4_nnx", a)
json.dump(dict(qwix=qwix.__version__, jax=jax.__version__, results=res), open("p6c_tiny_gptq_awq.json", "w"), indent=1)
