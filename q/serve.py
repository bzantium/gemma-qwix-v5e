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
p.add_argument("--calib", default="", help="C4 windows.npy for ptq: lines (q/c4_windows.py)")
args = p.parse_args()
TASKS = args.tasks.split(",")
PARAMS = {}  # linear type -> parameter count over all layers (filled after load)

import huggingface_hub as hf, transformers
from tunix.models.gemma4 import model as ml, params_safetensors as pl
from tunix.sft import utils as su
import qwix

tpu = jax.devices()[0]
cpu = jax.devices("cpu")[0]
d = hf.snapshot_download(args.repo, allow_patterns=["*.json", "*.jinja", "*.safetensors", "tokenizer*"])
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


# Everything per config lives in q/serve_core.py, reloaded whenever that file changes, so fixes to
# the evaluation do not cost another host load of the 12B (about 9 to 11 minutes).
import importlib
from q import serve_core as core
ctx = dict(args=args, TASKS=TASKS, inputs=inputs, tok=tok, tpu=tpu, model=model, layer_defs=layer_defs,
           emb_def=emb_def, norm_def=norm_def, emb_dev=emb_dev, norm_dev=norm_dev, cap=cap, meta=meta,
           PARAMS=PARAMS, su=su, letters=(letters if "mmlu" in TASKS else None),
           calib=(np.load(args.calib).astype(np.int32) if args.calib else None), store=None)
core_mtime = os.path.getmtime(core.__file__)
core.setup(ctx)
for t in TASKS:
    os.makedirs(os.path.join(args.out, t), exist_ok=True)

def queue_names():
    done = set()
    while True:
        lines = [l.strip() for l in open(args.queue).read().splitlines()] if os.path.exists(args.queue) else []
        new = [l for l in lines if l and not l.startswith("#") and l not in done]
        if not new:
            time.sleep(10); continue
        n = new[0]   # one line at a time, re-reading the file: lines inserted before STOP while running count
        if n == "STOP":
            return
        done.add(n); yield n

for line in queue_names():
    m = os.path.getmtime(core.__file__)
    if m != core_mtime:
        try:
            importlib.reload(core); core.setup(ctx); core_mtime = m
            print("reloaded serve_core", flush=True)
        except Exception:
            traceback.print_exc()
    try:
        core.run_line(line, ctx)
    except Exception:
        traceback.print_exc()
print("done", flush=True)
