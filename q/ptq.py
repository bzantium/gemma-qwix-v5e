"""P2-1: sequential post-training quantization of the 12B in the layer-streamed harness.

build(c, method, fmt) walks the 48 layers once. For layer i it captures the inputs of every linear
on the C4 calibration windows (as they come out of the already-quantized layers 0..i-1), quantizes
the layer's linears, stores them, and pushes the windows through the quantized layer. Methods:
  rtn   round-to-nearest, the Part 1 rule (a consistency check: must reproduce the Part 1 row)
  gptq  q/gptq_awq.py GPTQ (inverse Hessian on the host CPU for K > 4096)
  awq   q/gptq_awq.py AWQ per input group (q/kv/k, gate/up, attn_vec, down), loss on every 64th
        calibration token, activation means from all of them; scales folded into the weight
The store keeps each tensor as int8 half-codes plus block scales (and AWQ's channel scales), about
1 byte per weight on the host, so a quantized 12B sits next to the bf16 base (q/gptq_awq.py
half_codes). apply_layer decodes one layer on the device during evaluation (q/serve_core.py).
"""
import os
import time
import numpy as np
import jax, jax.numpy as jnp

from q.calib import add_stats, capture_fn, from_kn, hessian_of, to_kn, type_of
from q.gptq_awq import awq, from_half_codes, gptq, half_codes, rtn_kn
from q.grid import parse

GROUPS = (("q_einsum", "kv_einsum", "k_einsum"), ("gate_proj", "up_proj"), ("attn_vec_einsum",), ("down_proj",))
AWQ_SAMPLE_EVERY = 64


def path_str(path):
    s = "/".join(str(getattr(k, "key", getattr(k, "name", k))) for k in path)
    for suf in ("/.value", "/value"):
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


class Packed4:
    """int8 half-codes with at most 16 distinct values, kept as 4-bit indices (two per byte) plus a
    lookup table: half the host memory of int8, and nothing read back from disk."""
    def __init__(self, code):
        lut, idx = np.unique(code, return_inverse=True)
        assert len(lut) <= 16, len(lut)
        idx = idx.reshape(-1).astype(np.uint8)
        if idx.size % 2:
            idx = np.append(idx, np.uint8(0))
        self.packed = idx[0::2] | (idx[1::2] << 4)
        self.lut = np.zeros(16, np.int8); self.lut[:len(lut)] = lut
        self.shape = code.shape


def pack4(code):
    """Packed4 when the codes fit in 16 levels (int4, int4 asym and E2M1 half-codes do), else code."""
    return Packed4(code) if len(np.unique(code)) <= 16 else code


def _unpack(packed, lut, shape):
    idx = jnp.stack([packed & 15, packed >> 4], -1).reshape(-1)[: int(np.prod(shape))]
    return lut[idx.astype(jnp.int32)].reshape(shape)


_dec = {}


def _decode(code, S, cs, t, shape, b):
    p4 = isinstance(code, Packed4)
    key = (t, tuple(shape), cs is None, b, p4, code.shape if p4 else None)
    if key not in _dec:
        cshape = code.shape
        def f(code, S, cs=None):
            if p4:
                code = _unpack(code[0], code[1], cshape)
            return from_kn(from_half_codes(code, S, b, cs), t, shape).astype(jnp.bfloat16)
        _dec[key] = jax.jit(f)
    arg = (code.packed, code.lut) if p4 else code
    return _dec[key](arg, S) if cs is None else _dec[key](arg, S, cs)


def apply_layer(st_dev, lay, b):
    """State st_dev (on device) with each stored linear replaced by its decoded bf16 weight."""
    def f(path, w):
        k = path_str(path)
        if k not in lay:
            return w
        code, S, cs, t, shape = lay[k]
        return _decode(code, S, cs, t, shape, b)
    return jax.tree_util.tree_map_with_path(f, st_dev)


def build(c, method, fmt, chunk=4, log=print, store_dir=None):
    """With store_dir, the int8 codes go to .npy files there and are memory-mapped back, so the
    host keeps about 12 GB less in anonymous memory (the in-RAM store plus GPTQ temporaries got the
    server OOM-killed on a 47 GB host, 2026-12-06). Page cache is reclaimable, but reading the codes
    back made each eval pass about 3x slower; store_dir="pack4" keeps them in RAM as 4-bit indices."""
    model, dev = c["model"], c["tpu"]
    cal = c["calib"]
    n, T = cal.shape
    assert n % chunk == 0, (n, chunk)
    _, b, _ = parse(fmt)
    run = capture_fn(model, sample_every=AWQ_SAMPLE_EVERY if method == "awq" else 0)
    valid = jnp.ones((chunk, T), bool)
    su = c["su"]
    pos = jax.device_put(su.build_positions_from_mask(valid), dev)
    am = jax.device_put(su.make_causal_attn_mask(valid), dev)
    vd = jax.device_put(valid, dev)
    xs = [c["embed"](c["emb_dev"], jax.device_put(jnp.asarray(cal[k:k + chunk]), dev)) for k in range(0, n, chunk)]
    store, t0 = [], time.time()
    if store_dir and store_dir != "pack4":
        os.makedirs(store_dir, exist_ok=True)
    from q.serve_core import layer_fn
    for i, (gdef, st) in enumerate(c["layer_defs"]):
        t1 = time.time()
        st_dev = jax.device_put(st, dev)
        acc = None
        for x in xs:
            _, s = run(i, st_dev, x, pos, am, vd)
            acc = add_stats(acc, s)
        lins = {path_str(p): w for p, w in jax.tree_util.tree_leaves_with_path(st_dev.to_pure_dict())
                if type_of(path_str(p))}
        new = {}
        if method in ("rtn", "gptq"):
            for k, w in lins.items():
                t = type_of(k); w2 = to_kn(w, t).astype(jnp.float32)
                out, S = rtn_kn(w2, fmt) if method == "rtn" else gptq(w2, hessian_of(acc[t])[0], fmt, scales=True)
                new[k] = (out, S, None)
        elif method == "awq":
            for grp in GROUPS:
                ks = [k for k in lins if type_of(k) in grp]
                if not ks:
                    continue
                t0_ = type_of(ks[0])
                qs, s_ch, alpha = awq([to_kn(lins[k], type_of(k)).astype(jnp.float32) for k in ks],
                                      acc[t0_ + "/sample"], fmt, act=hessian_of(acc[t0_])[1], full=True)
                for k, (out, S) in zip(ks, qs):
                    new[k] = (out, S, s_ch)
        else:
            raise ValueError(method)
        lay = {}
        for k, (out, S, cs) in new.items():
            code = np.asarray(half_codes(out, S, b))
            if store_dir == "pack4":
                code = pack4(code)
            elif store_dir:
                f = os.path.join(store_dir, f"{i}_{len(lay)}.npy"); np.save(f, code)
                code = np.load(f, mmap_mode="r")
            lay[k] = (code, np.asarray(S),
                      None if cs is None else np.asarray(cs), type_of(k), tuple(lins[k].shape))
        store.append(lay)
        st_q = apply_layer(st_dev, lay, b)
        fn = layer_fn(c, i, gdef, st_q)
        xs = [fn(st_q, x, pos, am) for x in xs]
        jax.block_until_ready(xs)
        del st_dev, st_q, acc, new
        if i % 8 == 0 or i == len(c["layer_defs"]) - 1:
            log(f"ptq {method} {fmt} layer {i} {time.time() - t1:.1f}s total {time.time() - t0:.0f}s")
    return store, b
