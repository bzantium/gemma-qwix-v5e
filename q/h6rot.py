"""P2-4 follow-up (review P5, journal Round 26): does rotation help GPTQ where H6 found the cause?

stats(c, fmts, layers): the bf16 model, no quantized prefix. Two input streams per layer:
  fit   the C4 calibration windows (as GPTQ sees them in the build), Hessian Hc
  eval  the KL pick windows 0-15 (as q/h5.py), Hessian He and mean |x| per input channel
Per tensor in the chosen layers and per format, the local output error tr(D^T He D) of
  rtn        round to nearest
  rtn_had    round to nearest in the rotated basis (block Hadamard of the build, had_block(K)),
             rotated back (the rotation is its own inverse)
  rtn_had32  the same with a 32-wide Hadamard (MXFP4's scale block)
  gptq       GPTQ on Hc
  gptq_had   GPTQ on the rotated weight with R^T Hc R, rotated back
plus wnorm = tr(W^T He W) and act_max_over_median of the eval inputs. One JSON line per (layer,
type, format) in OUT/h6rot/h6rot.jsonl. The question it answers: is GPTQ + Hadamard's gain over
GPTQ larger on tensors with stronger activation outliers (rank correlation over tensors)?
"""
import json, os, time
import numpy as np
import jax, jax.numpy as jnp

from q.calib import add_stats, capture_fn, hessian_of, to_kn, type_of
from q.gptq_awq import gptq, had_block, hinv_upper, rot_k, rtn_kn
from q.h5 import _quad, path_str


def _rot_h(H, h):
    return rot_k(rot_k(H, h).T, h).T


def stats(c, fmts, layers, chunk=4, log=print):
    out_dir = os.path.join(c["args"].out, "h6rot"); os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "h6rot.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["layer"], r["type"], r["format"]) for r in map(json.loads, open(path))}
    dev, su, model = c["tpu"], c["su"], c["model"]
    from q.serve_core import layer_fn
    run = capture_fn(model)
    # eval stream: KL pick windows 0-15
    w, _ = c["inputs"]["kl"]["groups"][0]
    w = w[:16]; valid = w != c["tok"].pad_token_id
    vd = jnp.asarray(valid)
    e_pos = jax.device_put(su.build_positions_from_mask(vd), dev)
    e_am = jax.device_put(su.make_causal_attn_mask(vd), dev)
    e_vd = jax.device_put(vd, dev)
    xe = c["embed"](c["emb_dev"], jax.device_put(jnp.asarray(w), dev))
    # fit stream: C4 calibration windows
    cal = c["calib"]; n, T = cal.shape
    cv = jnp.ones((chunk, T), bool)
    c_pos = jax.device_put(su.build_positions_from_mask(cv), dev)
    c_am = jax.device_put(su.make_causal_attn_mask(cv), dev)
    c_vd = jax.device_put(cv, dev)
    xs = [c["embed"](c["emb_dev"], jax.device_put(jnp.asarray(cal[k:k + chunk]), dev)) for k in range(0, n, chunk)]
    t0 = time.time()
    last = max(layers)
    with open(path, "a") as f:
        for i, (gdef, st) in enumerate(c["layer_defs"]):
            if i > last:
                break
            st_dev = jax.device_put(st, dev)
            fn = layer_fn(c, i, gdef, st_dev)
            if i in layers:
                ye, se = run(i, st_dev, xe, e_pos, e_am, e_vd)
                acc = None
                for x in xs:
                    _, s = run(i, st_dev, x, c_pos, c_am, c_vd)
                    acc = add_stats(acc, s)
                with jax.default_matmul_precision("highest"):
                    for p, wt in jax.tree_util.tree_leaves_with_path(st_dev.to_pure_dict()):
                        t = type_of(path_str(p))
                        if t is None or all((i, t, fm) in done for fm in fmts):
                            continue
                        He, absx = hessian_of(se[t])
                        Hc, _ = hessian_of(acc[t])
                        W = to_kn(wt, t).astype(jnp.float32)
                        K = W.shape[0]; h = had_block(K)
                        Wr, Wr32 = rot_k(W, h), rot_k(W, 32)
                        hv = hinv_upper(Hc)
                        hv_r = hinv_upper(_rot_h(Hc, h))
                        Hcr = _rot_h(Hc, h)
                        base = dict(layer=i, type=t, K=int(K), N=int(W.shape[1]), had=int(h),
                                    wnorm=float(_quad(W, He)),
                                    act_max_over_median=float(jnp.max(absx) / jnp.maximum(jnp.median(absx), 1e-30)))
                        for fm in fmts:
                            if (i, t, fm) in done:
                                continue
                            r = dict(base, format=fm)
                            r["rtn"] = float(_quad(rtn_kn(W, fm)[0] - W, He))
                            r["rtn_had"] = float(_quad(rot_k(rtn_kn(Wr, fm)[0], h) - W, He))
                            r["rtn_had32"] = float(_quad(rot_k(rtn_kn(Wr32, fm)[0], 32) - W, He))
                            r["gptq"] = float(_quad(gptq(W, Hc, fm, hinv=hv) - W, He))
                            r["gptq_had"] = float(_quad(rot_k(gptq(Wr, Hcr, fm, hinv=hv_r), h) - W, He))
                            f.write(json.dumps(r) + "\n")
                        f.flush()
                del acc, se, ye
            xe = fn(st_dev, xe, e_pos, e_am)
            xs = [fn(st_dev, x, c_pos, c_am) for x in xs]
            jax.block_until_ready(xs)
            del st_dev
            if i in layers:
                log(f"h6rot layer {i} {time.time() - t0:.0f}s")
    return path
