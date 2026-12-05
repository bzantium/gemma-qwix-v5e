"""P6: do qwix's own GPTQ and AWQ (qwix.contrib, 0.1.10) run on the Tunix NNX Gemma, and do they beat
RTN at int4? CPU, Gemma 3 270M-it, calibration on WikiText-2 train, eval on test (P4 windows).
  python p6_cpu_gptq_awq.py [n_cal] [n_eval] [T]
"""
import json, os, sys, time, traceback
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
import huggingface_hub as hf
import qwix
from qwix.contrib import gptq, awq
from tunix.models.gemma3 import model as ml, params_safetensors as pl
from tunix.sft import utils as su
import transformers, pyarrow.parquet as pq

NC = int(sys.argv[1]) if len(sys.argv) > 1 else 16
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8
T = int(sys.argv[3]) if len(sys.argv) > 3 else 256
REPO = "google/gemma-3-270m-it"
LINEAR = r".*(q_einsum|kv_einsum|qkv_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj).*"
d = hf.snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
tok = transformers.AutoTokenizer.from_pretrained(d)
cfg = ml.ModelConfig.gemma3_270m_it()
model = pl.create_model_from_safe_tensors(d, cfg, None, dtype=jnp.bfloat16)

def windows(split, n, offset_chars=0):
    p = hf.hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset")
    text = "".join(pq.read_table(p).column("text").to_pylist())[offset_chars:offset_chars + 400 * n * T // 50 + 100000]
    ids = tok(text, add_special_tokens=False)["input_ids"]
    w = jnp.asarray(np.array([[tok.bos_token_id] + ids[i * T:(i + 1) * T - 1] for i in range(n)], dtype=np.int32))
    m = jnp.ones_like(w, dtype=jnp.bool_)
    return w, su.build_positions_from_mask(m), su.make_causal_attn_mask(m)
ev, evp, eva = windows("test", NW)
ca, cap, caa = windows("train", NC)

@nnx.jit
def logits_fn(m, t, p, a):
    return m(t, p, None, a)[0]
def nll(m):
    out = []
    for i in range(NW):
        lg = logits_fn(m, ev[i:i + 1], evp[i:i + 1], eva[i:i + 1]).astype(jnp.float32)
        lp = jax.nn.log_softmax(lg[0, :-1], -1)
        out.append(float(-jnp.take_along_axis(lp, ev[i, 1:, None], -1).mean()))
    return float(np.mean(out))

fp = nnx.state(model, nnx.Param).to_pure_dict()
inp = model.get_model_input()
res = dict(meta=dict(repo=REPO, n_cal=NC, n_eval=NW, T=T, qwix=qwix.__version__, jax=jax.__version__), runs={})
res["runs"]["bf16"] = dict(nll=nll(model)); print("bf16", res["runs"]["bf16"], flush=True)

def abstract(provider):
    def build():
        m = ml.Gemma3(cfg, rngs=nnx.Rngs(params=0))
        return qwix.quantize_model(m, provider, **m.get_model_input())
    return nnx.eval_shape(build)

def calibrate(provider):
    cal = qwix.quantize_model(model, provider, **inp)
    for i in range(NC):
        cal(ca[i:i + 1], cap[i:i + 1], None, caa[i:i + 1])
    return nnx.to_pure_dict(nnx.state(cal, qwix.QuantStat))

for tile in [None, 128]:
    kw = dict(weight_qtype="int4") | ({"tile_size": tile} if tile else {})
    tag = "g128" if tile else "pc"
    # RTN (plain qwix PTQ)
    try:
        q = abstract(qwix.PtqProvider([qwix.QuantizationRule(module_path=LINEAR, **kw)]))
        nnx.update(q, qwix.quantize_params(fp, q))
        res["runs"][f"rtn_int4_{tag}"] = dict(nll=nll(q))
    except Exception as e:
        traceback.print_exc(); res["runs"][f"rtn_int4_{tag}"] = dict(error=f"{type(e).__name__}: {e}"[:800])
    print(f"rtn_int4_{tag}", res["runs"][f"rtn_int4_{tag}"], flush=True)
    # GPTQ (qwix.contrib.gptq: one calibration pass over the float model, then quantize)
    try:
        rules = [gptq.GptqRule(module_path=LINEAR, **kw)]
        t0 = time.time(); stats = calibrate(gptq.GptqCalibrationProvider(rules))
        q = abstract(qwix.PtqProvider(rules))
        fp32 = jax.tree.map(lambda x: x.astype(jnp.float32) if os.environ.get("GPTQ_FP32") else x, fp)
        nnx.update(q, gptq.quantize_params(fp32, q, stats))
        res["runs"][f"gptq_int4_{tag}"] = dict(nll=nll(q), seconds=time.time() - t0)
    except Exception as e:
        traceback.print_exc(); res["runs"][f"gptq_int4_{tag}"] = dict(error=f"{type(e).__name__}: {e}"[:800])
    print(f"gptq_int4_{tag}", res["runs"][f"gptq_int4_{tag}"], flush=True)
    # AWQ (qwix.contrib.awq: activation stats, grid search, scales applied at inference)
    try:
        rules = [awq.AwqRule(module_path=LINEAR, **kw)]
        t0 = time.time(); stats = calibrate(awq.AwqCalibrationProvider(rules))
        qa = abstract(qwix.PtqProvider(rules))
        params = awq.quantize_params(fp, qa, stats)
        qi = abstract(awq.AwqInferenceProvider(rules))
        nnx.update(qi, params)
        res["runs"][f"awq_int4_{tag}"] = dict(nll=nll(qi), seconds=time.time() - t0)
    except Exception as e:
        traceback.print_exc(); res["runs"][f"awq_int4_{tag}"] = dict(error=f"{type(e).__name__}: {e}"[:800])
    print(f"awq_int4_{tag}", res["runs"][f"awq_int4_{tag}"], flush=True)
    json.dump(res, open(os.environ.get("P6_OUT", "p6_cpu_gptq_awq.json"), "w"), indent=1)
print("done")
