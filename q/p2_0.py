"""P2-0: memory and time dry run on a 2-layer slice of Gemma 4 12B (one sliding layer, then the first
global layer), before the Part 2 session is planned in detail.

  prep   load the 12B on the host once, stream N calibration windows to the slice input, save the
         slice weights, the slice input and the bf16 slice output (the teacher) to --dir
  gptq   capture the per-tensor Hessians on the slice (time per token), run GPTQ on every tensor
         for each --formats entry (compile and run timed apart), peak HBM
  train  --method blockap: all linear weights of the slice trained in float32 through a
         straight-through fake quantizer (scale rule fixed, as RTN), loss = MSE to the teacher
         --method lora: rank --rank adapters on the RTN-quantized slice, same loss
         peak HBM, median step time, loss at first and last step

Each mode is its own process so its peak HBM is clean. --tiny runs the same code on a random
6-layer model on CPU (tests/test_p2_0_tiny.py). Results: one JSON line per mode in --dir/p2_0.jsonl.
"""
import argparse, dataclasses, json, os, pickle, statistics, time
import numpy as np
import jax, jax.numpy as jnp
from flax import nnx
from tunix.models.gemma4 import model as ml
from tunix.sft import utils as su

from q.calib import add_stats, capture_fn, from_kn, hessian_of, to_kn, type_of
from q.gptq_awq import gptq, hinv_upper
from q.grid import fake_quant_grid
from q.stream import CONTRACT_AXIS

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["prep", "gptq", "train"])
p.add_argument("--dir", required=True)
p.add_argument("--tiny", action="store_true")
p.add_argument("--windows", default="data/kl_windows/windows.npy")
p.add_argument("--n", type=int, default=16, help="calibration windows (pick set 0..15)")
p.add_argument("--formats", default="g:int4a/128/bf16,g:e2m1/32/e8m0ocp")
p.add_argument("--method", default="blockap", choices=["blockap", "lora"])
p.add_argument("--rank", type=int, default=16)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--steps", type=int, default=12)
p.add_argument("--format", default="g:int4a/128/bf16")
args = p.parse_args()
dev = jax.devices()[0]
os.makedirs(args.dir, exist_ok=True)


def path_str(path):
    """Path of a leaf as a string, the same for a State leaf and a pure-dict leaf (no '/value')."""
    s = "/".join(str(getattr(k, "key", getattr(k, "name", k))) for k in path)
    for suf in ("/.value", "/value"):
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


def config():
    if args.tiny:
        return dataclasses.replace(ml.ModelConfig.gemma4_12b(), num_layers=6, num_embed=512, embed_dim=128,
                                   hidden_dim=256, num_heads=4, num_kv_heads=2, head_dim=64, sliding_window_size=8,
                                   global_key_size=128, vision_encoder=None, audio_encoder=None,
                                   dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_flash_attention=False)
    return dataclasses.replace(ml.ModelConfig.gemma4_12b(), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16,
                               use_flash_attention=False)


def peak_gb():
    s = dev.memory_stats() or {}
    return round(s.get("peak_bytes_in_use", 0) / 2**30, 3), round(s.get("bytes_limit", 0) / 2**30, 3)


def log(rec):
    rec.update(mode=args.mode, tiny=args.tiny, device=str(dev.device_kind), t=time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(json.dumps(rec), flush=True)
    with open(os.path.join(args.dir, "p2_0.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def mask_pos(valid):
    v = jnp.asarray(valid)
    return su.build_positions_from_mask(v), su.make_causal_attn_mask(v)


# ---------------------------------------------------------------- prep
if args.mode == "prep":
    t0 = time.time()
    cfg = config()
    if args.tiny:
        model = ml.Gemma4(cfg, rngs=nnx.Rngs(params=0), text_only=True)
        k = jax.random.key(2)  # the FFN kernels initialize to zeros; give them random values
        for l in model.layers:
            for m in (l.mlp.gate_proj, l.mlp.up_proj, l.mlp.down_proj):
                k, sub = jax.random.split(k)
                m.kernel.value = (0.05 * jax.random.normal(sub, m.kernel.value.shape)).astype(m.kernel.value.dtype)
        toks = np.asarray(jax.random.randint(jax.random.key(1), (args.n, 32), 0, cfg.num_embed), np.int32)
        valid = np.ones_like(toks, bool)
    else:
        import huggingface_hub as hf, transformers
        from tunix.models.gemma4 import params_safetensors as pl
        d = hf.snapshot_download("google/gemma-4-12B-it", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
        tok = transformers.AutoTokenizer.from_pretrained(d)
        cpu = jax.devices("cpu")[0]
        model = pl.create_model_from_safe_tensors(d, cfg, jax.sharding.Mesh(np.array([cpu]).reshape(1, 1), ("fsdp", "tp")), dtype=jnp.bfloat16)
        toks = np.load(args.windows)[: args.n].astype(np.int32)
        valid = toks != tok.pad_token_id
    load_s = time.time() - t0
    types = [str(l.attn.attn_type) for l in model.layers]
    g = next(i for i, l in enumerate(model.layers) if "GLOBAL" in str(l.attn.attn_type).upper())
    sl = [g - 1, g]
    pos, am = mask_pos(valid)
    pos, am = jax.device_put(pos, dev), jax.device_put(am, dev)
    x = jax.jit(lambda s, t: nnx.merge(*s).encode(t))(jax.device_put(nnx.split(model.embedder), dev), jax.device_put(toks, dev))
    xs = {}
    for i in range(g + 1):
        gdef, st = nnx.split(model.layers[i])
        if i == sl[0]:
            xs["x_in"] = np.asarray(x)
        x = jax.jit(lambda st, x, pos, am, gdef=gdef: nnx.merge(gdef, st)(x, pos, None, am)[1])(jax.device_put(st, dev), x, pos, am)
    xs["y_out"] = np.asarray(x)
    states = {i: jax.tree_util.tree_map(np.asarray, nnx.state(model.layers[i]).to_pure_dict()) for i in sl}
    with open(os.path.join(args.dir, "slice.pkl"), "wb") as f:
        pickle.dump(dict(slice=sl, states=states, valid=valid, types=types, **xs), f, protocol=4)
    log(dict(host_load_s=round(load_s), slice=sl, layer_types=types[: g + 1], n=int(args.n), tokens=int(valid.sum()),
             x_in_shape=list(xs["x_in"].shape), wall_s=round(time.time() - t0)))
    raise SystemExit

# ---------------------------------------------------------------- slice model (gptq, train)
with open(os.path.join(args.dir, "slice.pkl"), "rb") as f:
    S = pickle.load(f)
sl = S["slice"]
abstract = nnx.eval_shape(lambda: ml.Gemma4(config(), rngs=nnx.Rngs(params=0), text_only=True))
gdefs = [nnx.split(abstract.layers[i])[0] for i in sl]
states = []
for i in sl:
    st = nnx.split(abstract.layers[i])[1]
    st.replace_by_pure_dict(jax.tree_util.tree_map(jnp.asarray, S["states"][i]))
    states.append(jax.device_put(st, dev))
valid = S["valid"]; pos, am = mask_pos(valid)
pos, am, vd = jax.device_put(pos, dev), jax.device_put(am, dev), jax.device_put(jnp.asarray(valid), dev)
x_in = jax.device_put(jnp.asarray(S["x_in"]), dev); y_out = jax.device_put(jnp.asarray(S["y_out"]), dev)
n = x_in.shape[0]
del S

# ---------------------------------------------------------------- gptq
if args.mode == "gptq":
    run = capture_fn(abstract)
    rec = dict(slice=sl, tokens=int(valid.sum()), cap={}, gptq={})
    x = x_in
    for j, i in enumerate(sl):
        acc = None; times = []
        for rep in range(2):  # first pass includes compile
            t0 = time.time(); acc = None; xb = None
            for b0 in range(0, n, args.batch):
                b = slice(b0, b0 + args.batch)
                y, s = run(i, states[j], x[b], pos[b], am[b], vd[b])
                acc = add_stats(acc, s); xb = y if xb is None else jnp.concatenate([xb, y])
            jax.block_until_ready(acc); times.append(time.time() - t0)
        rec["cap"][str(i)] = dict(first_s=round(times[0], 2), s=round(times[1], 3),
                                  s_per_1k_tokens=round(1000 * times[1] / int(valid.sum()), 4))
        pure = jax.tree_util.tree_leaves_with_path(states[j].to_pure_dict())
        for path, w in pure:
            t = type_of(path_str(path))
            if t is None:
                continue
            H = hessian_of(acc[t])[0]
            th = []
            for rep in range(2):  # first call includes compile
                t0 = time.time(); hv = jax.block_until_ready(hinv_upper(H)); th.append(time.time() - t0)
            w2 = to_kn(w, t).astype(jnp.float32)
            for fmt in args.formats.split(","):
                tt = []
                for rep in range(2):
                    t0 = time.time(); out = jax.block_until_ready(gptq(w2, H, fmt, hinv=hv)); tt.append(time.time() - t0)
                rtn = to_kn(fake_quant_grid(w.astype(jnp.float32), fmt, CONTRACT_AXIS[t]), t)
                Xe = lambda q: float(jnp.sum((q - w2) * (H @ (q - w2))))  # output error, H-weighted
                rec["gptq"][f"{i}/{t}/{fmt}"] = dict(K=int(w2.shape[0]), N=int(w2.shape[1]),
                                                     hinv_s=round(th[1], 2), hinv_first_s=round(th[0], 2),
                                                     hinv_device=str(hv[0].devices().pop().platform),
                                                     first_s=round(tt[0], 2), s=round(tt[1], 3),
                                                     err_gptq_over_rtn=round(Xe(out) / max(Xe(rtn), 1e-30), 4))
                del out
            del H, hv
        log(dict(partial=True, **rec))
        x = xb
    rec["peak_gb"], rec["limit_gb"] = peak_gb()
    log(rec)
    raise SystemExit

# ---------------------------------------------------------------- train
import optax
fmt = args.format


def with_linears(st, fn):
    """Copy of State st with each linear leaf w replaced by fn(path, w)."""
    return jax.tree_util.tree_map_with_path(lambda p, w: fn(path_str(p), w) if type_of(path_str(p)) else w, st)


def ste(w, t):
    return w + jax.lax.stop_gradient(fake_quant_grid(w, fmt, CONTRACT_AXIS[t]) - w)


def linears(st):
    return {path_str(p): w for p, w in jax.tree_util.tree_leaves_with_path(st.to_pure_dict()) if type_of(path_str(p))}


if args.method == "blockap":
    params = [{k: w.astype(jnp.float32) for k, w in linears(st).items()} for st in states]

    base = states

    def eff_states(params, base):
        return [with_linears(st, lambda k, w, pr=pr: ste(pr[k], type_of(k)).astype(jnp.bfloat16))
                for st, pr in zip(base, params)]
else:
    _fq = {}

    def rtn_bf16(k, w):  # jitted per (type, shape): the eager version took minutes and 22 GB of host RAM
        t = type_of(k); key = (t, w.shape)
        if key not in _fq:
            _fq[key] = jax.jit(lambda w, t=t: fake_quant_grid(w.astype(jnp.float32), fmt, CONTRACT_AXIS[t]).astype(jnp.bfloat16))
        return _fq[key](w)
    frozen = [with_linears(st, rtn_bf16) for st in states]
    key = jax.random.key(0); params = []
    for st in frozen:
        d = {}
        for k, w in linears(st).items():
            K, N = to_kn(w, type_of(k)).shape; key, sub = jax.random.split(key)
            d[k] = (jax.random.normal(sub, (K, args.rank), jnp.float32) / np.sqrt(K), jnp.zeros((args.rank, N), jnp.float32))
        params.append(d)

    base = frozen  # passed to the jitted step as an argument: closed over, the frozen weights became
    # about 0.9 GB of constants in the program (29.6 s per step, 18 GB host RSS)

    def eff_states(params, base):
        def f(k, w, pr):
            A, B = pr[k]
            return (w.astype(jnp.float32) + from_kn(A @ B, type_of(k), w.shape)).astype(jnp.bfloat16)
        return [with_linears(st, lambda k, w, pr=pr: f(k, w, pr)) for st, pr in zip(base, params)]


def loss_fn(params, base, x, y, pos, am, v):
    for gdef, st in zip(gdefs, eff_states(params, base)):
        x = jax.checkpoint(lambda st, x, gdef=gdef: nnx.merge(gdef, st)(x, pos, None, am)[1])(st, x)
    e = jnp.sum((x.astype(jnp.float32) - y.astype(jnp.float32)) ** 2, -1)
    return jnp.sum(e * v) / jnp.maximum(jnp.sum(v), 1)


opt = optax.adamw(1e-5 if args.method == "blockap" else 1e-4)
ost = opt.init(params)


@jax.jit
def step(params, ost, base, x, y, pos, am, v):
    l, g = jax.value_and_grad(loss_fn)(params, base, x, y, pos, am, v)
    u, ost = opt.update(g, ost, params)
    return optax.apply_updates(params, u), ost, l


times, losses = [], []
for s in range(args.steps):
    b0 = (s * args.batch) % n; b = slice(b0, b0 + args.batch)
    t0 = time.time()
    params, ost, l = step(params, ost, base, x_in[b], y_out[b], pos[b], am[b], vd[b])
    l = float(l); times.append(time.time() - t0); losses.append(l)
n_train = sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(params))
pk, lim = peak_gb()
log(dict(method=args.method, rank=args.rank if args.method == "lora" else None, format=fmt, slice=sl, batch=args.batch,
         seq=int(x_in.shape[1]), steps=args.steps, trainable=n_train, first_step_s=round(times[0], 2),
         step_s_median=round(statistics.median(times[1:]), 4) if len(times) > 1 else None,
         loss_first=round(losses[0], 5), loss_last=round(losses[-1], 5), peak_gb=pk, limit_gb=lim))
