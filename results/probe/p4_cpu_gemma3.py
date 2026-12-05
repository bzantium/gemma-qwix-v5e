"""P4: qwix PTQ on a real small Gemma (Gemma 3 270M-it, text) on CPU, the stand-in until a v5e is free.

Per scheme (bf16, int8_w, int4_w, int4_w g128, w8a8): param bytes by dtype (JAX nbytes), process
RSS, NLL on WikiText-2 test windows, top-1 agreement with bf16, CPU forward time (CPU only, not a
TPU number). Same code path the TPU runs will use: Tunix NNX model + nnx.eval_shape +
qwix.quantize_model(PtqProvider) + qwix.quantize_params.
  python p4_cpu_gemma3.py [repo] [n_windows] [T]
"""
import json, os, sys, time
import jax, jax.numpy as jnp, numpy as np, psutil
from flax import nnx
import huggingface_hub as hf
import qwix
from tunix.models.gemma3 import model as ml, params_safetensors as pl
from tunix.sft import utils as su
import transformers

REPO = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-3-270m-it"
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8
T = int(sys.argv[3]) if len(sys.argv) > 3 else 256
CFG = {"google/gemma-3-270m-it": "gemma3_270m_it", "google/gemma-3-1b-it": "gemma3_1b_it"}[REPO]
LINEAR = r".*(q_einsum|kv_einsum|qkv_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj).*"
SCHEMES = {"int8_w": dict(weight_qtype="int8"), "int4_w": dict(weight_qtype="int4"),
           "int4_w_g128": dict(weight_qtype="int4", tile_size=128),
           "w8a8": dict(weight_qtype="int8", act_qtype="int8")}
proc = psutil.Process()
rss = lambda: proc.memory_info().rss / 2**30
import importlib.metadata as md
res = dict(meta=dict(repo=REPO, windows=NW, T=T, platform=jax.devices()[0].platform,
                     versions={k: md.version(k) for k in ["jax", "jaxlib", "flax", "qwix", "google-tunix", "transformers"]}),
           runs={})

d = hf.snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
tok = transformers.AutoTokenizer.from_pretrained(d)
cfg = getattr(ml.ModelConfig, CFG)()
rss0 = rss()
t0 = time.time()
model = pl.create_model_from_safe_tensors(d, cfg, None, dtype=jnp.bfloat16)
res["runs"]["load"] = dict(seconds=time.time() - t0, rss_gib=rss(), rss_before_gib=rss0)

p = hf.hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
import pyarrow.parquet as pq
text = "".join(pq.read_table(p).column("text").to_pylist())
ids = tok(text[:100000], add_special_tokens=False)["input_ids"]
win = np.array([[tok.bos_token_id] + ids[i * T:(i + 1) * T - 1] for i in range(NW)], dtype=np.int32)
tokens = jnp.asarray(win); mask = jnp.ones_like(tokens, dtype=jnp.bool_)
attn = su.make_causal_attn_mask(mask); pos = su.build_positions_from_mask(mask)

@nnx.jit
def logits_fn(m, t, p, a):
    return m(t, p, None, a)[0]

def param_bytes(m):
    by = {}
    for x in jax.tree_util.tree_leaves(nnx.state(m)):
        if hasattr(x, "dtype"):
            by[str(x.dtype)] = by.get(str(x.dtype), 0) + int(x.nbytes)
    return by

def evaluate(m, name, ref=None):
    nll, top = [], []
    for i in range(NW):
        lg = logits_fn(m, tokens[i:i + 1], pos[i:i + 1], attn[i:i + 1]).astype(jnp.float32)
        lp = jax.nn.log_softmax(lg[0, :-1], -1)
        nll.append(float(-jnp.take_along_axis(lp, tokens[i, 1:, None], -1).mean()))
        top.append(np.asarray(jnp.argmax(lg[0], -1)))
    top = np.stack(top)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); jax.block_until_ready(logits_fn(m, tokens[:1], pos[:1], attn[:1])); ts.append(time.perf_counter() - t0)
    by = param_bytes(m)
    r = dict(nll=float(np.mean(nll)), ppl=float(np.exp(np.mean(nll))), param_bytes_by_dtype=by,
             param_gib=sum(by.values()) / 2**30, rss_gib=rss(), cpu_forward_ms_median=1000 * float(np.median(ts)))
    if ref is not None:
        r["top1_agree"] = float((top == ref).mean())
    print(name, {k: v for k, v in r.items() if k != "param_bytes_by_dtype"}, flush=True)
    return r, top

res["runs"]["bf16"], ref = evaluate(model, "bf16")
fp = nnx.state(model, nnx.Param).to_pure_dict()
for name, kw in SCHEMES.items():
    try:
        rules = [qwix.QuantizationRule(module_path=LINEAR, **kw)]
        def build():
            m = ml.Gemma3(cfg, rngs=nnx.Rngs(params=0))
            return qwix.quantize_model(m, qwix.PtqProvider(rules), **m.get_model_input())
        q = nnx.eval_shape(build)
        nnx.update(q, qwix.quantize_params(fp, q))
        res["runs"][name], _ = evaluate(q, name, ref)
        del q
    except Exception as e:
        import traceback; traceback.print_exc()
        res["runs"][name] = dict(error=f"{type(e).__name__}: {e}"[:800])
    json.dump(res, open(f"p4_cpu_{CFG}.json", "w"), indent=1)
json.dump(res, open(f"p4_cpu_{CFG}.json", "w"), indent=1)
print("done")
