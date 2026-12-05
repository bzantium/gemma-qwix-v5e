"""P1: Gemma 4 E2B (text only) on one TPU v5e: bf16 vs qwix PTQ int8/int4 weight-only and w8a8.

For each scheme: HBM in use after building the model, NLL on a few WikiText-2 test windows, top-1
agreement with bf16, and the time of one jitted prefill forward (B=1, T=512). One process, cheap.
  python p1_quant_e2b.py /content/q/runs/p1.json
"""
import dataclasses, json, os, sys, time
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
import huggingface_hub as hf
import qwix
from tunix.models.gemma4 import model as ml, params_safetensors as pl
from tunix.sft import utils as su
import transformers

OUT = sys.argv[1]
REPO = "google/gemma-4-E2B-it"
LINEAR = r".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj).*"
SCHEMES = {
    "int8_w": dict(weight_qtype="int8"),
    "int4_w": dict(weight_qtype="int4"),
    "int4_w_g128": dict(weight_qtype="int4", tile_size=128),
    "w8a8": dict(weight_qtype="int8", act_qtype="int8"),
}
dev = jax.devices()[0]
def hbm():
    s = dev.memory_stats() or {}
    return dict(in_use_gib=s.get("bytes_in_use", 0) / 2**30, peak_gib=s.get("peak_bytes_in_use", 0) / 2**30,
                limit_gib=s.get("bytes_limit", 0) / 2**30)
res = dict(meta=dict(jax=jax.__version__, qwix=qwix.__version__, device=str(dev), repo=REPO), runs={})
res["runs"]["start"] = hbm()

d = hf.snapshot_download(REPO, max_workers=16)
tok = transformers.AutoTokenizer.from_pretrained(d)
cfg = ml.ModelConfig.gemma4_e2b()
cfg = dataclasses.replace(cfg, dtype=jnp.bfloat16)
t0 = time.time()
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
model = pl.create_model_from_safe_tensors(d, cfg, mesh, dtype=jnp.bfloat16)
res["runs"]["bf16_load_s"] = time.time() - t0

# Eval windows: WikiText-2 raw test, 8 windows of 512 tokens.
p = hf.hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
import pyarrow.parquet as pq
text = "".join(pq.read_table(p).column("text").to_pylist())
ids = tok(text[:200000])["input_ids"]
T, NW = 512, 8
win = np.array([[tok.bos_token_id] + ids[i * T:(i + 1) * T - 1] for i in range(NW)], dtype=np.int32)
tokens = jnp.asarray(win)
mask = jnp.ones_like(tokens, dtype=jnp.bool_)
attn = su.make_causal_attn_mask(mask)
pos = su.build_positions_from_mask(mask)

@nnx.jit
def logits_fn(m, t, p, a):
    out = m(t, p, None, a)
    return out[0] if isinstance(out, tuple) else out

def evaluate(m, name, ref_top1=None):
    nll, top1 = [], []
    for i in range(NW):
        lg = logits_fn(m, tokens[i:i + 1], pos[i:i + 1], attn[i:i + 1]).astype(jnp.float32)
        lp = jax.nn.log_softmax(lg[0, :-1], -1)
        tgt = tokens[i, 1:]
        nll.append(float(-jnp.take_along_axis(lp, tgt[:, None], -1).mean()))
        top1.append(np.asarray(jnp.argmax(lg[0], -1)))
    top1 = np.stack(top1)
    r = dict(nll=float(np.mean(nll)), ppl=float(np.exp(np.mean(nll))), **hbm())
    if ref_top1 is not None:
        r["top1_agree"] = float((top1 == ref_top1).mean())
    jax.block_until_ready(logits_fn(m, tokens[:1], pos[:1], attn[:1]))
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); jax.block_until_ready(logits_fn(m, tokens[:1], pos[:1], attn[:1])); ts.append(time.perf_counter() - t0)
    r["prefill512_ms_median"] = 1000 * float(np.median(ts))
    print(name, r, flush=True)
    return r, top1

r, ref = evaluate(model, "bf16")
res["runs"]["bf16"] = r
fp = nnx.state(model, nnx.Param).to_pure_dict()
graph_cfg = cfg

for name, kw in SCHEMES.items():
    try:
        rules = [qwix.QuantizationRule(module_path=LINEAR, **kw)]
        def build():
            m = ml.Gemma4(graph_cfg, rngs=nnx.Rngs(params=0), text_only=True)
            return qwix.quantize_model(m, qwix.PtqProvider(rules), **m.get_model_input())
        abs_q = nnx.eval_shape(build)
        qp = qwix.quantize_params(fp, abs_q)
        nnx.update(abs_q, qp)
        r, _ = evaluate(abs_q, name, ref)
        leaves = [x for x in jax.tree_util.tree_leaves(nnx.state(abs_q)) if hasattr(x, "dtype")]
        r["leaf_dtypes"] = sorted({str(x.dtype) for x in leaves})
        r["leaf_nbytes_gib"] = sum(x.nbytes for x in leaves) / 2**30
        res["runs"][name] = r
        del abs_q, qp
    except Exception as e:
        import traceback; traceback.print_exc()
        res["runs"][name] = dict(error=f"{type(e).__name__}: {e}"[:1000])
    json.dump(res, open(OUT, "w"), indent=1)
json.dump(res, open(OUT, "w"), indent=1)
print("done")
