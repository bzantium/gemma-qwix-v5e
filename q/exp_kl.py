"""Part 1 KL runs on Gemma 4 12B-it, layer-streamed from host RAM, one JSON per config (resumable).

  python -m q.exp_kl --out runs/kl --configs ref,int8_pc,int4_t64,...
`ref` caches the bf16 reference (top-128 log-probs, ids, logsumexp per token) in ref.npz; every
other config fake-quantizes all linear weights (attention q/kv/k/o, MLP gate/up/down) with that
format as each layer is loaded, then reports per-window KL(ref || q) over the reference top-128
(plus the reference mass those 128 cover), per-window NLL of the next token, and top-1 agreement.
Windows: 64 x 512 tokens from WikiText-2 test; windows 0-15 = "pick", 16-63 = "score".
A config "fmt@type1+type2" quantizes only those linear types with fmt and keeps the rest bf16;
"rule:<json>" maps linear type -> format.
"""
import argparse, json, os, time, re
import numpy as np
import jax, jax.numpy as jnp
from flax import nnx

from q.formats import FORMATS, fake_quant
from q.stream import CONTRACT_AXIS, LINEAR_RE

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--configs", required=True)
p.add_argument("--repo", default="google/gemma-4-12B-it")
p.add_argument("--windows", type=int, default=64)
p.add_argument("--T", type=int, default=512)
p.add_argument("--chunk", type=int, default=4, help="windows per head/metrics chunk")
p.add_argument("--clip", type=int, default=1)
p.add_argument("--queue", default="", help="after --configs, keep polling this file for more config names (one per line); STOP ends")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

import huggingface_hub as hf, transformers, pyarrow.parquet as pq
from tunix.models.gemma4 import model as ml, params_safetensors as pl
from tunix.sft import utils as su

tpu = jax.devices("tpu")[0] if jax.devices()[0].platform == "tpu" else jax.devices()[0]
cpu = jax.devices("cpu")[0]
d = hf.snapshot_download(args.repo, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
tok = transformers.AutoTokenizer.from_pretrained(d)

wfile = os.path.join(args.out, "windows.npy")
afile = os.path.join(args.out, "amask.npy")  # optional: weight per target position (chat windows: assistant tokens)
if os.path.exists(wfile):
    win = np.load(wfile)
else:
    pth = hf.hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    text = "".join(pq.read_table(pth).column("text").to_pylist())
    ids = tok(text, add_special_tokens=False)["input_ids"]
    T = args.T
    win = np.array([[tok.bos_token_id] + ids[i * (T - 1):(i + 1) * (T - 1)] for i in range(args.windows)], dtype=np.int32)
    np.save(wfile, win)

amask = np.load(afile) if os.path.exists(afile) else np.ones((win.shape[0], win.shape[1] - 1), np.float32)
t0 = time.time()
cfg = ml.ModelConfig.gemma4_12b()
import dataclasses
cfg = dataclasses.replace(cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_flash_attention=False)
cpu_mesh = jax.sharding.Mesh(np.array([cpu]).reshape(1, 1), ("fsdp", "tp"))
model = pl.create_model_from_safe_tensors(d, cfg, cpu_mesh, dtype=jnp.bfloat16)
load_s = time.time() - t0
print("loaded on host in", round(load_s), "s", flush=True)

layer_defs = [nnx.split(l) for l in model.layers]
emb_def, emb_state = nnx.split(model.embedder)
norm_def, norm_state = nnx.split(model.final_norm)
emb_dev = jax.device_put(emb_state, tpu); norm_dev = jax.device_put(norm_state, tpu)
cap = model.config.final_logit_softcap

tokens = jax.device_put(jnp.asarray(win), tpu)
mask = jnp.ones_like(tokens, dtype=jnp.bool_)
attn = su.make_causal_attn_mask(mask); pos = su.build_positions_from_mask(mask)

embed = jax.jit(lambda s, t: nnx.merge(emb_def, s).encode(t))
fns = {}
def layer_fn(i, gdef, st):
    key = (model.layers[i].attn.attn_type, tuple((x.shape, str(x.dtype)) for x in jax.tree_util.tree_leaves(st)))
    if key not in fns:
        def f(state, x, positions, m, gdef=gdef):
            _, y, _ = nnx.merge(gdef, state)(x, positions, None, m)
            return y
        fns[key] = jax.jit(f)
    return fns[key]

@jax.jit
def logits_of(es, ns, x):
    lg = nnx.merge(emb_def, es).decode(nnx.merge(norm_def, ns)(x)).astype(jnp.float32)
    return jnp.tanh(lg / cap) * cap if cap is not None else lg

@jax.jit
def ref_metrics(lg, tgt):
    lse = jax.nn.logsumexp(lg, -1)
    v, i = jax.lax.top_k(lg, 128)
    lp_t = jnp.take_along_axis(lg, tgt[..., None], -1)[..., 0] - lse
    return v - lse[..., None], i, lse, lp_t

@jax.jit
def q_metrics(lg, tgt, ref_lp, ref_idx, w):
    lse = jax.nn.logsumexp(lg, -1)
    q_at = jnp.take_along_axis(lg, ref_idx, -1) - lse[..., None]
    p = jnp.exp(ref_lp)
    kl_tok = jnp.sum(p * (ref_lp - q_at), -1)          # over the ref top-128
    mass = jnp.sum(p, -1)
    lp_t = jnp.take_along_axis(lg, tgt[..., None], -1)[..., 0] - lse
    agree = jnp.argmax(lg, -1) == ref_idx[..., 0]
    n = jnp.maximum(w.sum(-1), 1.0)
    wm = lambda a: (a * w).sum(-1) / n
    return wm(kl_tok), wm(mass), wm(-lp_t), wm(agree.astype(jnp.float32))

def ltype(path):
    m = LINEAR_RE.search(path); return m.group(1) if m else None

def make_transform(spec):
    """spec: dict linear-type -> format name (missing type = keep bf16)."""
    def tr(path, w):
        t = ltype(path)
        f = spec.get(t)
        if f is None:
            return w
        return fake_quant(w, FORMATS[f], CONTRACT_AXIS[t], clip_search=bool(args.clip)).astype(w.dtype)
    return tr

ALL = ["q_einsum", "kv_einsum", "k_einsum", "attn_vec_einsum", "gate_proj", "up_proj", "down_proj"]
def parse(cfgname):
    if cfgname == "ref":
        return {}
    if cfgname.startswith("rule:"):
        return json.loads(cfgname[5:])
    if "@" in cfgname:
        f, types = cfgname.split("@")
        return {t: f for t in types.split("+")}
    return {t: cfgname for t in ALL}

def stream_hidden(spec):
    x = embed(emb_dev, tokens)
    tr = make_transform(spec) if spec else None
    jtr = {}
    for i, (gdef, st) in enumerate(layer_defs):
        st_dev = jax.device_put(st, tpu)
        if tr is not None:
            def f(path, w):
                s = "/".join(str(getattr(k, "key", k)) for k in path)
                if not LINEAR_RE.search(s):
                    return w
                key = (s.split("/")[-2] if "/" in s else s, w.shape)
                if key not in jtr:
                    jtr[key] = jax.jit(lambda ww, s=s: tr(s, ww))
                return jtr[key](w)
            st_dev = jax.tree_util.tree_map_with_path(f, st_dev)
        x = layer_fn(i, gdef, st_dev)(st_dev, x, pos, attn)
        del st_dev
    return x

def safe(n): return re.sub(r"[^A-Za-z0-9_.@+-]", "_", n)[:120]
ref_file = os.path.join(args.out, "ref.npz")
meta = dict(repo=args.repo, jax=jax.__version__, windows=int(win.shape[0]), T=int(win.shape[1]), clip=args.clip,
            host_load_s=load_s)
import qwix; meta["qwix"] = qwix.__version__

def names():
    for n in [c for c in args.configs.split(",") if c]:
        yield n
    if not args.queue:
        return
    done = set()
    while True:
        lines = [l.strip() for l in open(args.queue).read().splitlines()] if os.path.exists(args.queue) else []
        new = [l for l in lines if l and l not in done]
        if "STOP" in new:
            return
        if not new:
            time.sleep(10); continue
        for n in new:
            done.add(n); yield n

for name in names():
    outf = os.path.join(args.out, safe(name) + ".json")
    if os.path.exists(outf) and name != "ref":
        print("skip", name, flush=True); continue
    if name == "ref" and os.path.exists(ref_file):
        print("skip ref", flush=True); continue
    try:
        spec = parse(name)
    except Exception as e:
        print("bad config", name, e, flush=True); continue
    try:
        t1 = time.time()
        x = stream_hidden(spec); x.block_until_ready()
        t_stream = time.time() - t1
        tgt = jnp.concatenate([tokens[:, 1:], tokens[:, -1:]], 1)  # last position is ignored below
        T = tokens.shape[1]
        if name == "ref":
            outs = [ref_metrics(logits_of(emb_dev, norm_dev, x[c:c + args.chunk, :T - 1]), tgt[c:c + args.chunk, :T - 1])
                    for c in range(0, x.shape[0], args.chunk)]
            lp, idx, lse, lpt = [np.concatenate([np.asarray(o[k]) for o in outs]) for k in range(4)]
            np.savez(ref_file, lp=lp.astype(np.float16), idx=idx.astype(np.int32), lse=lse, lpt=lpt)
            nllw = -(lpt * amask).sum(-1) / np.maximum(amask.sum(-1), 1)
            r = dict(config=name, nll_per_window=nllw.tolist(), stream_s=t_stream, total_s=time.time() - t1, **meta)
        else:
            ref = np.load(ref_file)
            outs = []
            for c in range(0, x.shape[0], args.chunk):
                lg = logits_of(emb_dev, norm_dev, x[c:c + args.chunk, :T - 1])
                outs.append(q_metrics(lg, tgt[c:c + args.chunk, :T - 1],
                                      jnp.asarray(ref["lp"][c:c + args.chunk], jnp.float32), jnp.asarray(ref["idx"][c:c + args.chunk]),
                                          jnp.asarray(amask[c:c + args.chunk])))
            kl, mass, nll, agree = [np.concatenate([np.asarray(o[k]) for o in outs]) for k in range(4)]
            r = dict(config=name, spec=spec, kl_per_window=kl.tolist(), ref_mass_per_window=mass.tolist(),
                     nll_per_window=nll.tolist(), top1_agree_per_window=agree.tolist(),
                     kl_mean=float(kl.mean()), nll_mean=float(nll.mean()), stream_s=t_stream, total_s=time.time() - t1, **meta)
    except Exception as e:
        import traceback; traceback.print_exc()
        r = dict(config=name, error=f"{type(e).__name__}: {e}"[:1000], **meta)
        outf = outf.replace(".json", ".failed.json")
    json.dump(r, open(outf, "w"), indent=1)
    print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if not k.endswith("window") and k not in ("spec",)}, flush=True)
print("done")
