"""One long-lived process per runtime: loads Gemma 4 12B-it on the host once, then evaluates
quantization configs from a queue file, each in ONE layer-streamed pass that serves every task.

  python -m q.serve --out runs/p1 --tasks kl,mmlu --queue runs/p1/queue.txt

Queue: one config per line (added any time; STOP ends). Config names:
  ref                 bf16 reference (needed first; later configs are compared with it)
  <fmt>               every linear weight (attention q/kv/k/o, MLP gate/up/down) in format <fmt>
  <fmt>@t1+t2         only those linear types in <fmt>, the rest bf16
  rule:<json>         {"linear type": "fmt", ...}; missing types stay bf16
  ...  "/noclip" suffix turns the per-block MSE clip search off.
Tasks (outputs in <out>/<task>/<config>.json, plus .npz with per-item arrays):
  kl    chat windows (<out>/kl_windows/{windows,amask}.npy): KL(ref||q) over the ref top-128 on
        assistant targets, NLL, top-1 agreement, per window
  wiki  WikiText-2 windows (<out>/wiki_windows/windows.npy): same, all targets
  mmlu  MMLU-Pro 2,500 (data/mmlu_pro_2500.json), zero-shot, thinking off, next-token letter
        log-probs after "The answer is ("; per-item prediction and correctness
"""
import argparse, json, os, re, time, dataclasses, traceback
import numpy as np
import jax, jax.numpy as jnp
from flax import nnx

from q.formats import FORMATS, fake_quant
from q import grid as G
from q.stream import CONTRACT_AXIS, LINEAR_RE

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--tasks", default="kl,mmlu")
p.add_argument("--queue", required=True)
p.add_argument("--repo", default="google/gemma-4-12B-it")
p.add_argument("--mmlu", default="data/mmlu_pro_2500.json")
p.add_argument("--mmlu_n", type=int, default=0, help="first n items only (smoke)")
p.add_argument("--group_tokens", type=int, default=32768)
args = p.parse_args()
TASKS = args.tasks.split(",")
PARAMS = {}  # linear type -> parameter count over all layers (filled after load)

import huggingface_hub as hf, transformers
from tunix.models.gemma4 import model as ml, params_safetensors as pl
from tunix.sft import utils as su
import qwix

tpu = jax.devices()[0]
cpu = jax.devices("cpu")[0]
d = hf.snapshot_download(args.repo, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
tok = transformers.AutoTokenizer.from_pretrained(d)

# ---------- task inputs: list of groups (tokens [B,L] int32, valid [B,L] bool) ----------
def load_windows(sub):
    w = np.load(os.path.join(args.out, sub, "windows.npy"))
    af = os.path.join(args.out, sub, "amask.npy")
    am = np.load(af) if os.path.exists(af) else np.ones((w.shape[0], w.shape[1] - 1), np.float32)
    return w, am

inputs = {}
if "kl" in TASKS:
    w, am = load_windows("kl_windows")
    inputs["kl"] = dict(groups=[(w, w != tok.pad_token_id)], amask=am)
if "wiki" in TASKS:
    w, am = load_windows("wiki_windows")
    inputs["wiki"] = dict(groups=[(w, np.ones_like(w, bool))], amask=am)
if "mmlu" in TASKS:
    from q import mmlu_pro as mp
    items = mp.load(args.mmlu)
    if args.mmlu_n:
        items = items[: args.mmlu_n]
    letters = np.array(mp.letter_ids(tok))
    seqs = [tok(mp.prompt(tok, it), add_special_tokens=False)["input_ids"] for it in items]
    assert all(s[0] == tok.bos_token_id for s in seqs)
    order = np.argsort([len(s) for s in seqs], kind="stable")
    groups, gidx = [], []
    i = 0
    while i < len(order):
        L = int(np.ceil(len(seqs[order[i]]) / 64) * 64)
        # grow the group while the padded length (set by its longest member) keeps B*L under budget
        j = i
        while j < len(order):
            Lj = int(np.ceil(len(seqs[order[j]]) / 64) * 64)
            if (j - i + 1) * Lj > args.group_tokens:
                break
            L = Lj; j += 1
        idx = order[i:j]
        tk = np.full((len(idx), L), tok.pad_token_id, np.int32); va = np.zeros((len(idx), L), bool)
        for r, k in enumerate(idx):
            tk[r, : len(seqs[k])] = seqs[k]; va[r, : len(seqs[k])] = True
        groups.append((tk, va)); gidx.append(idx); i = j
    nopt = np.array([len(it["options"]) for it in items]); ans = np.array([it["answer_index"] for it in items])
    inputs["mmlu"] = dict(groups=groups, gidx=gidx, nopt=nopt, ans=ans)
    print("mmlu", len(items), "items in", len(groups), "groups, padded tokens", sum(g[0].size for g in groups), flush=True)

# ---------- model on host ----------
t0 = time.time()
cfg = dataclasses.replace(ml.ModelConfig.gemma4_12b(), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_flash_attention=False)
model = pl.create_model_from_safe_tensors(d, cfg, jax.sharding.Mesh(np.array([cpu]).reshape(1, 1), ("fsdp", "tp")), dtype=jnp.bfloat16)
load_s = time.time() - t0
print("loaded on host in", round(load_s), "s", flush=True)
layer_defs = [nnx.split(l) for l in model.layers]
emb_def, emb_state = nnx.split(model.embedder)
norm_def, norm_state = nnx.split(model.final_norm)
emb_dev = jax.device_put(emb_state, tpu); norm_dev = jax.device_put(norm_state, tpu)
cap = model.config.final_logit_softcap
for gdef, st in layer_defs:
    for path, x in jax.tree_util.tree_leaves_with_path(st):
        m = LINEAR_RE.search("/".join(str(getattr(k, "key", k)) for k in path))
        if m:
            PARAMS[m.group(1)] = PARAMS.get(m.group(1), 0) + int(np.prod(x.shape))
print("linear params by type", PARAMS, flush=True)
meta = dict(repo=args.repo, jax=jax.__version__, qwix=qwix.__version__, host_load_s=load_s)

dev_groups = []  # (task, gi, tokens, positions, attn)
for t in TASKS:
    for gi, (tk, va) in enumerate(inputs[t]["groups"]):
        tkd = jax.device_put(jnp.asarray(tk), tpu); vad = jnp.asarray(va)
        dev_groups.append((t, gi, tkd, jax.device_put(su.build_positions_from_mask(vad), tpu),
                           jax.device_put(su.make_causal_attn_mask(vad), tpu)))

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
    return v - lse[..., None], i, jnp.take_along_axis(lg, tgt[..., None], -1)[..., 0] - lse

@jax.jit
def q_metrics(lg, tgt, ref_lp, ref_idx, w):
    lse = jax.nn.logsumexp(lg, -1)
    q_at = jnp.take_along_axis(lg, ref_idx, -1) - lse[..., None]
    pr = jnp.exp(ref_lp)
    kl_tok = jnp.sum(pr * (ref_lp - q_at), -1)
    lp_t = jnp.take_along_axis(lg, tgt[..., None], -1)[..., 0] - lse
    agree = (jnp.argmax(lg, -1) == ref_idx[..., 0]).astype(jnp.float32)
    n = jnp.maximum(w.sum(-1), 1.0); wm = lambda a: (a * w).sum(-1) / n
    return wm(kl_tok), wm(jnp.sum(pr, -1)), wm(-lp_t), wm(agree)

# ---------- configs ----------
ALL = ["q_einsum", "kv_einsum", "k_einsum", "attn_vec_einsum", "gate_proj", "up_proj", "down_proj"]
def parse(name):
    clip = not name.endswith("/noclip")
    n = name[: -len("/noclip")] if not clip else name
    if n == "ref":
        spec = {}
    elif n.startswith("rule:"):
        spec = json.loads(n[5:])
    elif "@" in n:
        f, types = n.split("@"); spec = {t: f for t in types.split("+")}
    else:
        spec = {t: n for t in ALL}
    for t, f in spec.items():
        assert t in ALL and (f in FORMATS or f.startswith("g:")), (t, f)
        if f.startswith("g:"):
            G.parse(f)
    return spec, clip

jtr = {}
def quantize_layer(st_dev, spec, clip):
    def f(path, w):
        s = "/".join(str(getattr(k, "key", k)) for k in path)
        m = LINEAR_RE.search(s)
        if not m or m.group(1) not in spec:
            return w
        t = m.group(1); fm = spec[t]
        key = (t, fm, clip, w.shape, str(w.dtype))
        if key not in jtr:
            if fm.startswith("g:"):
                jtr[key] = jax.jit(lambda ww: G.fake_quant_grid(ww, fm, CONTRACT_AXIS[t], clip_search=clip).astype(ww.dtype))
            else:
                jtr[key] = jax.jit(lambda ww: fake_quant(ww, FORMATS[fm], CONTRACT_AXIS[t], clip_search=clip).astype(ww.dtype))
        return jtr[key](w)
    return jax.tree_util.tree_map_with_path(f, st_dev)

def stream(spec, clip, tasks):
    gs = [g for g in dev_groups if g[0] in tasks]
    xs = [embed(emb_dev, g[2]) for g in gs]
    for i, (gdef, st) in enumerate(layer_defs):
        st_dev = jax.device_put(st, tpu)
        if spec:
            st_dev = quantize_layer(st_dev, spec, clip)
        fn = layer_fn(i, gdef, st_dev)
        xs = [fn(st_dev, x, g[3], g[4]) for x, g in zip(xs, gs)]
        del st_dev
    jax.block_until_ready(xs)
    return xs, gs

def bits_of(f):
    return G.eff_bits(f) if f.startswith("g:") else FORMATS[f].bpw
def eff_bits_of(spec):
    tot = sum(PARAMS.values())
    return sum(PARAMS[t] * (bits_of(spec[t]) if t in spec else 16.0) for t in PARAMS) / tot

def safe(n): return re.sub(r"[^A-Za-z0-9_.@+-]", "_", n)[:150]

def finish_windows(task, name, x, r_common):
    w, am = inputs[task]["groups"][0][0], inputs[task]["amask"]
    T = w.shape[1]; tk = jnp.asarray(w); tgt = tk[:, 1:]
    reff = os.path.join(args.out, task, "ref.npz")
    out = []
    ref = np.load(reff) if name != "ref" else None
    for c in range(0, w.shape[0], 4):
        lg = logits_of(emb_dev, norm_dev, x[c:c + 4, : T - 1])
        if name == "ref":
            out.append(ref_metrics(lg, tgt[c:c + 4]))
        else:
            out.append(q_metrics(lg, tgt[c:c + 4], jnp.asarray(ref["lp"][c:c + 4], jnp.float32),
                                 jnp.asarray(ref["idx"][c:c + 4]), jnp.asarray(am[c:c + 4])))
    cat = lambda k: np.concatenate([np.asarray(o[k]) for o in out])
    if name == "ref":
        lp, idx, lpt = cat(0), cat(1), cat(2)
        np.savez(reff, lp=lp.astype(np.float16), idx=idx.astype(np.int32), lpt=lpt)
        nll = -(lpt * am).sum(-1) / np.maximum(am.sum(-1), 1)
        return dict(nll_per_window=nll.tolist(), nll_mean=float(nll.mean()), **r_common)
    kl, mass, nll, agree = cat(0), cat(1), cat(2), cat(3)
    return dict(kl_per_window=kl.tolist(), ref_mass_per_window=mass.tolist(), nll_per_window=nll.tolist(),
                top1_agree_per_window=agree.tolist(), kl_mean=float(kl.mean()), nll_mean=float(nll.mean()), **r_common)

@jax.jit
def last_letter_logits(es, ns, x, valid, letters):
    last = valid.sum(-1) - 1
    h = jnp.take_along_axis(x, last[:, None, None], 1)[:, 0]
    return logits_of(es, ns, h[:, None])[:, 0][:, letters]

def finish_mmlu(name, xs_mmlu, r_common):
    I = inputs["mmlu"]; n = len(I["ans"])
    ll = np.zeros((n, 10), np.float32)
    for (tk, va), idx, x in zip(I["groups"], I["gidx"], xs_mmlu):
        ll[idx] = np.asarray(last_letter_logits(emb_dev, norm_dev, x, jnp.asarray(va), jnp.asarray(letters)))
    for k in range(n):
        ll[k, I["nopt"][k]:] = -np.inf
    lp = ll - np.log(np.exp(ll - ll.max(1, keepdims=True)).sum(1, keepdims=True)) - ll.max(1, keepdims=True)
    pred = lp.argmax(1); correct = pred == I["ans"]
    np.savez(os.path.join(args.out, "mmlu", safe(name) + ".npz"), lp=lp.astype(np.float32), pred=pred, correct=correct)
    r = dict(acc=float(correct.mean()), n=int(n), **r_common)
    reff = os.path.join(args.out, "mmlu", "ref.npz")
    if name != "ref" and os.path.exists(reff):
        ref = np.load(reff); rc = ref["correct"]
        pr = np.exp(ref["lp"]); fin = np.isfinite(ref["lp"])
        r["letter_kl_mean"] = float(np.where(fin, pr * (ref["lp"] - np.where(fin, lp, 0)), 0).sum(1).mean())
        r["agree_with_ref"] = float((pred == ref["pred"]).mean())
        r["b_ref_only"] = int((rc & ~correct).sum()); r["c_q_only"] = int((~rc & correct).sum())
    return r

for t in TASKS:
    os.makedirs(os.path.join(args.out, t), exist_ok=True)

def queue_names():
    done = set()
    while True:
        lines = [l.strip() for l in open(args.queue).read().splitlines()] if os.path.exists(args.queue) else []
        new = [l for l in lines if l and not l.startswith("#") and l not in done]
        if not new:
            time.sleep(10); continue
        for n in new:
            if n == "STOP":
                return
            done.add(n); yield n

for line in queue_names():
    # "config" or "config | task1,task2" (default: every task the server was started with)
    name, _, tsel = [x.strip() for x in line.partition("|")]
    want = [t for t in (tsel.split(",") if tsel else TASKS) if t in TASKS]
    todo = [t for t in want if not os.path.exists(os.path.join(args.out, t, safe(name) + ".json"))]
    if not todo:
        print("skip", name, flush=True); continue
    try:
        # pick up edits to q/grid.py without reloading the 12B (grid formats only; jits rebuilt)
        import importlib; importlib.reload(G)
        for k in [k for k in jtr if k[1].startswith("g:")]:
            del jtr[k]
        spec, clip = parse(name)
        t1 = time.time()
        xs, gs = stream(spec, clip, todo)
        t_stream = time.time() - t1
        rc = dict(config=name, spec=spec, clip=clip, stream_s=t_stream, eff_bits=eff_bits_of(spec), **meta)
        for t in todo:
            sel = [x for x, g in zip(xs, gs) if g[0] == t]
            r = finish_mmlu(name, sel, rc) if t == "mmlu" else finish_windows(t, name, sel[0], rc)
            r["total_s"] = time.time() - t1
            json.dump(r, open(os.path.join(args.out, t, safe(name) + ".json"), "w"), indent=1)
            print(t, name, {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()
                            if k in ("kl_mean", "nll_mean", "acc", "letter_kl_mean", "agree_with_ref", "stream_s", "total_s")}, flush=True)
        del xs
    except Exception as e:
        traceback.print_exc()
        json.dump(dict(config=name, error=f"{type(e).__name__}: {e}"[:2000]), open(os.path.join(args.out, "failed_" + safe(name) + ".json"), "w"))
print("done", flush=True)
