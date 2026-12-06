"""P2-2: where the 4-bit loss sits (H5) and why (H6), in the layer-streamed harness.

stats(c, fmts): one pass of the KL pick windows (0-15) through the bf16 model. Per layer, the inputs
of every linear are captured (q/calib.py) and, per tensor and format, with D = Q(W) - W in the
(K, N) layout and H = 2 X^T X / n:
  err        local output error tr(D^T H D) with only this tensor quantized (bf16 inputs)
  err_rel    err / tr(W^T H W)
  err_a      H6 (a): bf16 kept for the rows of the top 1% input channels by mean |x|
  err_b      H6 (b): bf16 kept for the same number of weights in the blocks with the largest max |w|
  err_c      H6 (c), MXFP4 only: the exact block scale amax / 6 instead of the E8M0 OCP rule
  stats      act_max_over_median (input channels), w_blockmax_over_rms (mean over blocks),
             e8m0_scale_ratio (MXFP4: mean OCP scale / exact scale)
One JSON line per (layer, type, format) in OUT/h5/h5_stats.jsonl.

select(rows, fmt, mode, share, seed): tensors to keep in bf16 at a parameter share of the linear
weights: mode 'top' ranks by err per parameter, 'rand' draws at random until the same share.
"""
import json, math, os, time
import numpy as np
import jax, jax.numpy as jnp

from q.calib import add_stats, capture_fn, hessian_of, to_kn, type_of
from q.gptq_awq import rtn_kn
from q.grid import parse

KEEP_FRAC = 0.01


def path_str(path):
    s = "/".join(str(getattr(k, "key", getattr(k, "name", k))) for k in path)
    for suf in ("/.value", "/value"):
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


@jax.jit
def _quad(D, H):
    return jnp.sum(D * (H @ D))


def _metrics(W, H, absx, fmt):
    elem, b, scale = parse(fmt)
    K, N = W.shape
    out, S = rtn_kn(W, fmt)
    D = out - W
    r = dict(err=float(_quad(D, H)), wnorm=float(_quad(W, H)))
    m = max(1, math.ceil(KEEP_FRAC * K))
    top_rows = jnp.argsort(-absx)[:m]
    r["err_a"] = float(_quad(D.at[top_rows].set(0.0), H))
    wb = jnp.abs(W).reshape(K // b, b, N).max(1)                      # (K/b, N) block max
    nblk = max(1, (m * N) // b)
    thr = jnp.sort(wb.ravel())[-nblk]
    keep = jnp.repeat(wb >= thr, b, axis=0)
    r["err_b"] = float(_quad(jnp.where(keep, 0.0, D), H))
    if scale.startswith("e8m0"):
        exact = rtn_kn(W, f"g:{elem}/{b}/bf16", clip_search=False)[0]
        r["err_c"] = float(_quad(exact - W, H))
        amax = jnp.abs(W).reshape(K // b, b, N).max(1)
        r["e8m0_scale_ratio"] = float(jnp.mean(S / jnp.maximum(amax / 6.0, 1e-30)))
    rms = jnp.sqrt(jnp.mean(W.reshape(K // b, b, N) ** 2, 1))
    r["w_blockmax_over_rms"] = float(jnp.mean(wb / jnp.maximum(rms, 1e-30)))
    r["act_max_over_median"] = float(jnp.max(absx) / jnp.maximum(jnp.median(absx), 1e-30))
    return r


def stats(c, fmts, log=print):
    out_dir = os.path.join(c["args"].out, "h5"); os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "h5_stats.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["layer"], r["type"], r["format"]) for r in map(json.loads, open(path))}
    dev = c["tpu"]
    w, _ = c["inputs"]["kl"]["groups"][0]
    w = w[:16]; valid = w != c["tok"].pad_token_id
    su = c["su"]
    vd = jnp.asarray(valid)
    pos, am = jax.device_put(su.build_positions_from_mask(vd), dev), jax.device_put(su.make_causal_attn_mask(vd), dev)
    vd = jax.device_put(vd, dev)
    x = c["embed"](c["emb_dev"], jax.device_put(jnp.asarray(w), dev))
    run = capture_fn(c["model"])
    t0 = time.time()
    with open(path, "a") as f:
        for i, (gdef, st) in enumerate(c["layer_defs"]):
            st_dev = jax.device_put(st, dev)
            y, s = run(i, st_dev, x, pos, am, vd)
            for p, wt in jax.tree_util.tree_leaves_with_path(st_dev.to_pure_dict()):
                t = type_of(path_str(p))
                if t is None:
                    continue
                H, absx = hessian_of(s[t])
                W = to_kn(wt, t).astype(jnp.float32)
                for fmt in fmts:
                    if (i, t, fmt) in done:
                        continue
                    r = dict(layer=i, type=t, format=fmt, numel=int(W.size), K=int(W.shape[0]), N=int(W.shape[1]),
                             tokens=int(valid.sum()), **_metrics(W, H, absx, fmt))
                    r["err_rel"] = r["err"] / max(r["wnorm"], 1e-30)
                    f.write(json.dumps(r) + "\n")
            f.flush()
            x = y
            del st_dev, s
            if i % 8 == 0:
                log(f"h5 stats layer {i} {time.time() - t0:.0f}s")
    return path


def select(rows, fmt, mode, share, seed=0):
    rows = [r for r in rows if r["format"] == fmt]
    total = sum(r["numel"] for r in rows)
    if mode == "top":
        order = sorted(rows, key=lambda r: -r["err"] / r["numel"])
    elif mode == "rand":
        order = [rows[k] for k in np.random.default_rng(seed).permutation(len(rows))]
    else:
        raise ValueError(mode)
    keep, n = [], 0
    for r in order:
        if n >= share * total:
            break
        keep.append(f"{r['layer']}/{r['type']}"); n += r["numel"]
    return keep, n / total
