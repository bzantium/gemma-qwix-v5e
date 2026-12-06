"""Per-config evaluation for q.serve (reloaded when this file changes; see q/serve.py)."""
import json, os, re, shutil, time, traceback, importlib
import numpy as np
import jax, jax.numpy as jnp
from flax import nnx
from q.formats import FORMATS, fake_quant
from q import grid as G
from q.stream import CONTRACT_AXIS, LINEAR_RE

ALL = ["q_einsum", "kv_einsum", "k_einsum", "attn_vec_einsum", "gate_proj", "up_proj", "down_proj"]
CHUNK_TOKENS = 196608  # tokens streamed together: activations about 1.5 GB bf16, updated in place

def _reload_kl_windows(c):
    """If OUT/kl_windows/RELOAD exists: replace the KL windows in memory from that folder, move the KL
    outputs made with the old windows to OUT/kl_stale/, and mark the KL reference for recomputation.
    (Used once on 2026-12-06 when stale windows had been uploaded; see journal.)"""
    out = c["args"].out; d = os.path.join(out, "kl_windows")
    if "kl" not in c["TASKS"] or not os.path.exists(os.path.join(d, "RELOAD")):
        return False
    w = np.load(os.path.join(d, "windows.npy")); am = np.load(os.path.join(d, "amask.npy"))
    c["inputs"]["kl"] = dict(groups=[(w, w != c["tok"].pad_token_id)], amask=am)
    stale = os.path.join(out, "kl_stale"); os.makedirs(stale, exist_ok=True)
    for f in os.listdir(os.path.join(out, "kl")):
        os.replace(os.path.join(out, "kl", f), os.path.join(stale, f))
    os.remove(os.path.join(d, "RELOAD"))
    print("kl windows reloaded; old kl outputs moved to kl_stale", flush=True)
    return True


def _trim_and_log(name):
    """Return freed host memory to the OS and log what is left (run 2 grew by about 6 GB per ptq line)."""
    import gc, ctypes
    jax.clear_caches()   # compiled programs of earlier lines (host RSS grew to 34 GB after FORMATS rows)
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    try:
        rss = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/self/status")
               if l.startswith(("RssAnon", "RssFile"))}
        cpu = [a for a in jax.live_arrays() if a.devices() and next(iter(a.devices())).platform == "cpu"]
        print(f"mem after {name}: {rss} MB; live cpu arrays {len(cpu)} "
              f"{sum(a.nbytes for a in cpu) / 2**30:.2f} GB", flush=True)
    except Exception as e:
        print("mem log failed", type(e).__name__, e, flush=True)


def setup(c):
    """Build device-side groups and jitted functions once per (re)load."""
    importlib.reload(G)
    _trim_and_log("setup")
    redo_ref = _reload_kl_windows(c)
    su, tpu = c["su"], c["tpu"]
    groups = []  # dicts: task, gi, tokens, positions, attn, valid(np), n_tokens
    for t in c["TASKS"]:
        for gi, (tk, va) in enumerate(c["inputs"][t]["groups"]):
            vad = jnp.asarray(va)
            groups.append(dict(task=t, gi=gi, tokens=jax.device_put(jnp.asarray(tk), tpu),
                               positions=jax.device_put(su.build_positions_from_mask(vad), tpu),
                               attn=jax.device_put(su.make_causal_attn_mask(vad), tpu), valid=va, n=tk.size))
    c["groups"] = groups
    emb_def, norm_def, cap, model = c["emb_def"], c["norm_def"], c["cap"], c["model"]
    c["embed"] = jax.jit(lambda s, t: nnx.merge(emb_def, s).encode(t))
    c["fns"] = {}; c["jtr"] = {}

    def logits_of(es, ns, x):
        lg = nnx.merge(emb_def, es).decode(nnx.merge(norm_def, ns)(x)).astype(jnp.float32)
        return jnp.tanh(lg / cap) * cap if cap is not None else lg
    c["logits_of"] = jax.jit(logits_of)

    @jax.jit
    def ref_metrics(lg, tgt):
        lse = jax.nn.logsumexp(lg, -1)
        v, i = jax.lax.top_k(lg, 128)
        return v - lse[..., None], i, jnp.take_along_axis(lg, tgt[..., None], -1)[..., 0] - lse
    c["ref_metrics"] = ref_metrics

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
    c["q_metrics"] = q_metrics

    @jax.jit
    def last_letter_logits(es, ns, x, valid, letters):
        last = valid.sum(-1) - 1
        h = jnp.take_along_axis(x, last[:, None, None], 1)[:, 0]
        return logits_of(es, ns, h[:, None])[:, 0][:, letters]
    c["last_letter_logits"] = last_letter_logits
    if redo_ref:
        run_line("ref | kl", c)

def layer_fn(c, i, gdef, st):
    key = (c["model"].layers[i].attn.attn_type, tuple((x.shape, str(x.dtype)) for x in jax.tree_util.tree_leaves(st)))
    if key not in c["fns"]:
        def f(state, x, positions, m, gdef=gdef):
            _, y, _ = nnx.merge(gdef, state)(x, positions, None, m)
            return y
        c["fns"][key] = jax.jit(f)
    return c["fns"][key]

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

def bits_of(f):
    return G.eff_bits(f) if f.startswith("g:") else FORMATS[f].bpw

def eff_bits_of(c, spec):
    P = c["PARAMS"]; tot = sum(P.values())
    return sum(P[t] * (bits_of(spec[t]) if t in spec else 16.0) for t in P) / tot

def quantize_layer(c, st_dev, spec, clip):
    jtr = c["jtr"]
    def f(path, w):
        s = "/".join(str(getattr(k, "key", k)) for k in path)
        m = LINEAR_RE.search(s)
        if not m or m.group(1) not in spec:
            return w
        t = m.group(1); fm = spec[t]
        if f"{c.get('_layer')}/{t}" in c.get("keep", ()):   # keep: lines (q/h5.py), this tensor stays bf16
            return w
        key = (t, fm, clip, w.shape, str(w.dtype))
        if key not in jtr:
            if fm.startswith("g:"):
                jtr[key] = jax.jit(lambda ww: G.fake_quant_grid(ww, fm, CONTRACT_AXIS[t], clip_search=clip).astype(ww.dtype))
            else:
                def fq(ww, fm=fm, t=t):
                    # full-precision f32 matmuls (the Hadamard rotation of *_had formats); Part 1's
                    # int4_t64_had row ran at the TPU default (bf16 passes), rerun 2026-12-06
                    with jax.default_matmul_precision("highest"):
                        return fake_quant(ww, FORMATS[fm], CONTRACT_AXIS[t], clip_search=clip).astype(ww.dtype)
                jtr[key] = jax.jit(fq)
        return jtr[key](w)
    return jax.tree_util.tree_map_with_path(f, st_dev)

def stream_chunk(c, gs, spec, clip):
    """All groups gs through the 48 layers, one layer's weights on device at a time."""
    xs = [c["embed"](c["emb_dev"], g["tokens"]) for g in gs]
    for i, (gdef, st) in enumerate(c["layer_defs"]):
        st_dev = jax.device_put(st, c["tpu"])
        c["_layer"] = i
        if c.get("store") is not None:   # a ptq: line, weights from the store (q/ptq.py)
            from q import ptq
            st_dev = ptq.apply_layer(st_dev, c["store"][0][i], c["store"][1])
        elif spec:
            st_dev = quantize_layer(c, st_dev, spec, clip)
        fn = layer_fn(c, i, gdef, st_dev)
        for j, g in enumerate(gs):
            xs[j] = fn(st_dev, xs[j], g["positions"], g["attn"])  # old buffer freed as we go
        del st_dev
    jax.block_until_ready(xs)
    return xs

def chunks(gs):
    out, cur, n = [], [], 0
    for g in gs:
        if cur and n + g["n"] > CHUNK_TOKENS:
            out.append(cur); cur, n = [], 0
        cur.append(g); n += g["n"]
    if cur:
        out.append(cur)
    return out

def safe(n): return re.sub(r"[^A-Za-z0-9_.@+-]", "_", n)[:150]

def finish_windows(c, task, name, x, rc):
    out_dir = c["args"].out
    w, am = c["inputs"][task]["groups"][0][0], c["inputs"][task]["amask"]
    T = w.shape[1]; tgt = jnp.asarray(w)[:, 1:]
    reff = os.path.join(out_dir, task, "ref.npz")
    ref = np.load(reff) if name != "ref" else None
    out = []
    for k in range(0, w.shape[0], 4):
        lg = c["logits_of"](c["emb_dev"], c["norm_dev"], x[k:k + 4, : T - 1])
        if name == "ref":
            out.append(c["ref_metrics"](lg, tgt[k:k + 4]))
        else:
            out.append(c["q_metrics"](lg, tgt[k:k + 4], jnp.asarray(ref["lp"][k:k + 4], jnp.float32),
                                      jnp.asarray(ref["idx"][k:k + 4]), jnp.asarray(am[k:k + 4])))
    cat = lambda i: np.concatenate([np.asarray(o[i]) for o in out])
    if name == "ref":
        lp, idx, lpt = cat(0), cat(1), cat(2)
        np.savez(reff, lp=lp.astype(np.float16), idx=idx.astype(np.int32), lpt=lpt)
        mass = np.exp(lp.astype(np.float32)).sum(-1)
        nll = -(lpt * am).sum(-1) / np.maximum(am.sum(-1), 1)
        return dict(nll_per_window=nll.tolist(), nll_mean=float(nll.mean()),
                    top128_mass_mean=float((mass * am).sum() / am.sum()), **rc)
    kl, mass, nll, agree = cat(0), cat(1), cat(2), cat(3)
    return dict(kl_per_window=kl.tolist(), ref_mass_per_window=mass.tolist(), nll_per_window=nll.tolist(),
                top1_agree_per_window=agree.tolist(), kl_mean=float(kl.mean()), nll_mean=float(nll.mean()), **rc)

def finish_mmlu(c, name, ll, rc):
    I = c["inputs"]["mmlu"]; n = len(I["ans"])
    ll = ll.copy()
    for k in range(n):
        ll[k, I["nopt"][k]:] = -np.inf
    mx = ll.max(1, keepdims=True)
    lp = ll - mx - np.log(np.exp(ll - mx).sum(1, keepdims=True))
    pred = lp.argmax(1); correct = pred == I["ans"]
    np.savez(os.path.join(c["args"].out, "mmlu", safe(name) + ".npz"), lp=lp.astype(np.float32), pred=pred, correct=correct)
    r = dict(acc=float(correct.mean()), n=int(n), **rc)
    reff = os.path.join(c["args"].out, "mmlu", "ref.npz")
    if name != "ref" and os.path.exists(reff):
        ref = np.load(reff); rcor = ref["correct"]
        pr = np.exp(ref["lp"]); fin = np.isfinite(ref["lp"])
        r["letter_kl_mean"] = float(np.where(fin, pr * (np.where(fin, ref["lp"], 0) - np.where(fin, lp, 0)), 0).sum(1).mean())
        r["agree_with_ref"] = float((pred == ref["pred"]).mean())
        r["b_ref_only"] = int((rcor & ~correct).sum()); r["c_q_only"] = int((~rcor & correct).sum())
    return r

BAPDIAG = [(2e-5, 1e-4, 1), (2e-5, 1e-5, 1), (2e-6, 1e-5, 1), (2e-6, 1e-6, 1), (2e-5, 1e-4, 8), (2e-6, 1e-5, 8)]


def run_line(line, c):
    out_dir = c["args"].out
    name, _, tsel = [x.strip() for x in line.partition("|")]
    if name.startswith("h5stats:"):   # h5stats:<fmt>,<fmt>  (q/h5.py; writes OUT/h5/h5_stats.jsonl)
        from q import h5
        importlib.reload(h5)
        try:
            h5.stats(c, name.split(":", 1)[1].split(","), log=lambda m: print(m, flush=True))
            print("h5 stats done", flush=True)
        except Exception:
            traceback.print_exc()
        return
    if name.startswith("bapdiag:"):   # bapdiag:<layers>@<method>:<fmt>  Block-AP settings on the first layers
        from q import calib, gptq_awq, blockap, ptq
        for m in (calib, gptq_awq, blockap, ptq):
            importlib.reload(m)
        n, rest = name.split(":", 1)[1].split("@")
        method, fmt = rest.split(":", 1)
        os.makedirs(os.path.join(out_dir, "bapdiag"), exist_ok=True)
        path = os.path.join(out_dir, "bapdiag", "bapdiag.jsonl")
        c["ptq_max_layers"] = int(n)
        try:
            for lrw, lrs, acc in BAPDIAG:
                blockap.LR_W, blockap.LR_S, blockap.ACCUM = lrw, lrs, acc
                c.pop("bap_stats", None)
                ptq.build(c, method, fmt, log=lambda m: print(m, flush=True), store_dir="pack4",
                          fallback_dir=os.path.join(out_dir, "store_tmp"))
                for r in c["bap_stats"]:
                    r = dict(r, lr_w=lrw, lr_s=lrs, accum=acc, method=method, fmt=fmt)
                    print("bapdiag", json.dumps(r), flush=True)
                    open(path, "a").write(json.dumps(r) + "\n")
            print("bapdiag done", flush=True)
        except Exception:
            traceback.print_exc()
        finally:
            c.pop("ptq_max_layers", None); c.pop("bap_stats", None); c.pop("store", None)
        return
    if name.startswith("h6rot:"):   # h6rot:<layer>,<layer>@<fmt>,<fmt>  (q/h6rot.py; OUT/h6rot/h6rot.jsonl)
        from q import calib, gptq_awq, h5, h6rot
        for m in (calib, gptq_awq, h5, h6rot):
            importlib.reload(m)
        try:
            ly, fm = name.split(":", 1)[1].split("@")
            h6rot.stats(c, fm.split(","), [int(x) for x in ly.split(",")], log=lambda m: print(m, flush=True))
            print("h6rot done", flush=True)
        except Exception:
            traceback.print_exc()
        return
    want = [t for t in (tsel.split(",") if tsel else c["TASKS"]) if t in c["TASKS"]]
    todo = [t for t in want if not os.path.exists(os.path.join(out_dir, t, safe(name) + ".json"))]
    if not todo:
        print("skip", name, flush=True); return
    if name != "ref" and any(not os.path.exists(os.path.join(out_dir, t, "ref.npz")) for t in todo):
        print("no ref yet for", name, todo, flush=True); return
    try:
        build_s = None; kept = None
        if name.startswith("keep:"):   # keep:<fmt>:<top|rand>:<share>[:<seed>], selection from h5_stats.jsonl
            from q import h5
            importlib.reload(h5)
            parts = name.split(":")
            fmt, mode, share = ":".join(parts[1:3]), parts[3], float(parts[4])
            seed = int(parts[5]) if len(parts) > 5 else 0
            G.parse(fmt)
            rows = [json.loads(l) for l in open(os.path.join(out_dir, "h5", "h5_stats.jsonl"))]
            keep, kept = h5.select(rows, fmt, mode, share, seed)
            c["keep"] = set(keep)
            spec, clip = {t: fmt for t in ALL}, True
        elif name.startswith("ptq:"):   # ptq:<rtn|gptq|awq>:<grid format>, built on the C4 calibration windows
            from q import ptq, gptq_awq, calib, blockap
            importlib.reload(calib); importlib.reload(gptq_awq); importlib.reload(blockap); importlib.reload(ptq)
            c.pop("bap_stats", None)
            _, method, fmt = name.split(":", 2)
            G.parse(fmt); assert c.get("calib") is not None, "serve needs --calib for ptq lines"
            tb = time.time()
            c["store"] = ptq.build(c, method, fmt, log=lambda m: print(m, flush=True),
                                   store_dir=os.environ.get("Q_STORE", "pack4"),
                                   fallback_dir=os.path.join(c["args"].out, "store_tmp"))
            build_s = time.time() - tb
            spec, clip = {t: fmt for t in ALL}, True   # for eff_bits; stream_chunk uses the store
        else:
            spec, clip = parse(name)
        t1 = time.time()
        gs = [g for g in c["groups"] if g["task"] in todo]
        xs_win = {}; I = c["inputs"].get("mmlu")
        ll = np.zeros((len(I["ans"]), 10), np.float32) if I is not None and "mmlu" in todo else None
        for ch in chunks(gs):
            xs = stream_chunk(c, ch, spec, clip)
            for g, x in zip(ch, xs):
                if g["task"] == "mmlu":
                    ll[I["gidx"][g["gi"]]] = np.asarray(c["last_letter_logits"](c["emb_dev"], c["norm_dev"], x,
                                                        jnp.asarray(g["valid"]), jnp.asarray(c["letters"])))
                else:
                    xs_win[g["task"]] = x
            del xs
        t_stream = time.time() - t1
        rc = dict(config=name, spec=spec, clip=clip, stream_s=t_stream, eff_bits=eff_bits_of(c, spec), **c["meta"])
        if build_s is not None:
            rc.update(build_s=build_s, calib_shape=list(c["calib"].shape))
            ex = c.get("ptq_extra") or {}
            if ex.get("kept_rows"):   # +orow: bf16 rows on top of the grid format (indices not counted)
                share = ex["kept_rows"] / ex["numel"]
                rc.update(kept_rows_share=share, eff_bits=share * 16 + (1 - share) * rc["eff_bits"])
            if c.get("bap_stats"):   # +bap: per-layer held-out loss before/after Block-AP, steps, seconds
                rc.update(bap=c["bap_stats"])
        if kept is not None:
            rc.update(kept_share=kept, kept=sorted(c["keep"]),
                      eff_bits=kept * 16 + (1 - kept) * G.eff_bits(spec["q_einsum"]))
        for t in todo:
            r = finish_mmlu(c, name, ll, rc) if t == "mmlu" else finish_windows(c, t, name, xs_win[t], rc)
            r["total_s"] = time.time() - t1
            json.dump(r, open(os.path.join(out_dir, t, safe(name) + ".json"), "w"), indent=1)
            print(t, name, {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()
                            if k in ("kl_mean", "nll_mean", "top128_mass_mean", "acc", "letter_kl_mean", "agree_with_ref",
                                     "eff_bits", "stream_s", "total_s")}, flush=True)
    except Exception as e:
        traceback.print_exc()
        json.dump(dict(config=name, error=f"{type(e).__name__}: {e}"[:2000]),
                  open(os.path.join(out_dir, "failed_" + safe(name) + ".json"), "w"))
    finally:
        c["store"] = None   # free the host copy of a ptq model before the next line
        shutil.rmtree(os.path.join(c["args"].out, "store_tmp"), ignore_errors=True)
        c["keep"] = ()
        _trim_and_log(name)
