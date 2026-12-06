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
from q.gptq_awq import awq, from_half_codes, gptq, had_block, half_codes, rot_k, rtn_kn, rtn_kn_keep
from q.grid import parse

GROUPS = (("q_einsum", "kv_einsum", "k_einsum"), ("gate_proj", "up_proj"), ("attn_vec_einsum",), ("down_proj",))
AWQ_SAMPLE_EVERY = 64


def path_str(path):
    s = "/".join(str(getattr(k, "key", getattr(k, "name", k))) for k in path)
    for suf in ("/.value", "/value"):
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


def _pack_halves(idx):
    """4-bit indices -> uint8, first half of the flat array in the low nibbles, second half in the
    high ones (not interleaved: a trailing axis of 2 is padded to 128 lanes on the TPU, about 64x
    the memory, which failed with a 14 GB program reservation on 2026-12-06)."""
    idx = idx.reshape(-1).astype(np.uint8)
    if idx.size % 2:
        idx = np.append(idx, np.uint8(0))
    h = idx.size // 2
    return idx[:h] | (idx[h:] << 4)


def _unpack_halves(packed, n):
    return jnp.concatenate([packed & 15, packed >> 4])[:n].astype(jnp.int32)


class Packed4:
    """int8 half-codes with at most 16 distinct values, kept as 4-bit indices (two per byte) plus a
    lookup table: half the host memory of int8, and nothing read back from disk."""
    def __init__(self, code):
        lut, idx = np.unique(code, return_inverse=True)
        assert len(lut) <= 16, len(lut)
        self.packed = _pack_halves(idx)
        self.lut = np.zeros(16, np.int8); self.lut[:len(lut)] = lut
        self.shape = code.shape


class Packed4Blk:
    """int8 half-codes that need more than 16 levels per tensor but at most 16 per block (int4 asym:
    c = 2 (q - z) with a per-block zero point z, so one block spans 0..15 steps of 2 and includes 0):
    4-bit indices plus a per-(block, column) int8 offset and a global step."""
    def __init__(self, code, b, step, off, idx):
        self.packed = _pack_halves(idx)
        self.off, self.step, self.b, self.shape = off, step, b, code.shape


def _try_blk(code, b):
    K, N = code.shape
    if K % b:
        return None
    step = 2 if not np.any(code & 1) else 1
    blk = code.reshape(K // b, b, N).astype(np.int16)
    off = np.minimum(blk.min(1), 0)                          # (K / b, N), keeps 0 representable
    idx = (blk - off[:, None, :]) // step
    if idx.max() > 15:
        return None
    return Packed4Blk(code, b, step, off.astype(np.int8), idx.reshape(K, N))


def pack4(code, b=None):
    """Packed4 when the codes fit in 16 levels per tensor (int4 sym, E2M1), Packed4Blk when they fit
    per block (int4 asym), else the int8 code unchanged."""
    if len(np.unique(code)) <= 16:
        return Packed4(code)
    return (_try_blk(code, b) if b else None) or code


def _unpack(packed, lut, shape):
    idx = _unpack_halves(packed, int(np.prod(shape))).reshape(shape)
    out = jnp.zeros(shape, jnp.int8)
    for j in range(16):   # elementwise select instead of a gather from the 16-entry table
        out = jnp.where(idx == j, lut[j], out)
    return out


def _unpack_blk(packed, off, shape, step, b):
    K, N = shape
    idx = _unpack_halves(packed, K * N).reshape(K, N)
    return (idx * step + jnp.repeat(off.astype(jnp.int32), b, axis=0)).astype(jnp.int8)


_dec = {}


def _decode(code, S, cs, t, shape, b, ex=None):
    """ex: None or dict(rows=(idx, bf16 values) of input rows kept exact, h=Hadamard block)."""
    ex = ex or {}
    p4 = isinstance(code, Packed4); pb = isinstance(code, Packed4Blk)
    rows = ex.get("rows"); h = ex.get("h")
    key = (t, tuple(shape), cs is None, b, p4, pb, code.shape if (p4 or pb) else None,
           code.step if pb else None, None if rows is None else len(rows[0]), h)
    if key not in _dec:
        cshape = code.shape; cstep = code.step if pb else None; cb = code.b if pb else b
        def f(code, S, cs=None, rows=None):
            if p4:
                code = _unpack(code[0], code[1], cshape)
            elif pb:
                code = _unpack_blk(code[0], code[1], cshape, cstep, cb)
            w = from_half_codes(code, S, b, cs)
            if rows is not None:
                w = w.at[rows[0]].set(rows[1].astype(jnp.float32))
            if h:
                w = rot_k(w, h)
            return from_kn(w, t, shape).astype(jnp.bfloat16)
        _dec[key] = jax.jit(f)
    arg = (code.packed, code.lut) if p4 else (code.packed, code.off) if pb else code
    return _dec[key](arg, S, cs, rows)


def parse_method(method):
    """'rtn', 'gptq', 'awq', optionally '+had[@t1,t2]' (block Hadamard on the input axis) and
    '+orow<f>[@t1,t2]' (top f of input channels by calibration mean |x| kept as bf16 rows),
    '+bap' (Block-AP on top, q/blockap.py; int4 asym, with or without +had);
    the @ list limits the option to those tensor types."""
    parts = method.split("+")
    opt = dict(base=parts[0], had=None, orow=None, bap=False)
    for p in parts[1:]:
        name, _, types = p.partition("@")
        types = frozenset(types.split(",")) if types else None
        if name == "had":
            opt["had"] = types or "all"
        elif name.startswith("orow"):
            opt["orow"] = (float(name[4:]), types or "all")
        elif name == "bap":
            opt["bap"] = True
        else:
            raise ValueError(p)
    assert opt["base"] in ("rtn", "gptq", "awq") and not (opt["base"] == "awq" and (opt["had"] or opt["orow"])), method
    assert not opt["bap"] or (opt["base"] in ("rtn", "gptq") and not opt["orow"]), method
    return opt


def _on(sel, t):
    return sel is not None and (sel == "all" or t in sel)


def apply_layer(st_dev, lay, b):
    """State st_dev (on device) with each stored linear replaced by its decoded bf16 weight."""
    def f(path, w):
        k = path_str(path)
        if k not in lay:
            return w
        code, S, cs, t, shape, *ex = lay[k]
        return _decode(code, S, cs, t, shape, b, ex[0] if ex else None)
    return jax.tree_util.tree_map_with_path(f, st_dev)


def build(c, method, fmt, chunk=4, log=print, store_dir=None, fallback_dir=None):
    """On the TPU the default f32 matmul runs in bf16 passes. The quantization math (inverse
    Hessians, GPTQ, AWQ, rotations) runs at full precision and the capture Hessian uses an explicit
    HIGHEST matmul (q/calib.py), while the calibration forward keeps the default, as in evaluation.
    The P2-1 GPTQ/AWQ rows before 2026-12-06 05:05 UTC ran entirely at the default precision."""
    return _build(c, method, fmt, chunk, log, store_dir, fallback_dir)


def _build(c, method, fmt, chunk=4, log=print, store_dir=None, fallback_dir=None):
    """With store_dir, the int8 codes go to .npy files there and are memory-mapped back, so the
    host keeps about 12 GB less in anonymous memory (the in-RAM store plus GPTQ temporaries got the
    server OOM-killed on a 47 GB host, 2026-12-06). Page cache is reclaimable, but reading the codes
    back made each eval pass about 3x slower; store_dir="pack4" keeps them in RAM as 4-bit indices."""
    model, dev = c["model"], c["tpu"]
    cal = c["calib"]
    n, T = cal.shape
    assert n % chunk == 0, (n, chunk)
    _, b, _ = parse(fmt)
    opt = parse_method(method)
    c["ptq_extra"] = dict(kept_rows=0, numel=0)
    run = capture_fn(model, sample_every=AWQ_SAMPLE_EVERY if opt["base"] == "awq" else 0,
                     with_xtx=opt["base"] != "rtn")
    valid = jnp.ones((chunk, T), bool)
    su = c["su"]
    pos = jax.device_put(su.build_positions_from_mask(valid), dev)
    am = jax.device_put(su.make_causal_attn_mask(valid), dev)
    vd = jax.device_put(valid, dev)
    xs = [c["embed"](c["emb_dev"], jax.device_put(jnp.asarray(cal[k:k + chunk]), dev)) for k in range(0, n, chunk)]
    if opt["bap"]:
        assert parse(fmt)[0] == "int4a", fmt
        from q import blockap
        xs_fp = [np.asarray(x) for x in xs]   # bf16 stream for the Block-AP teacher, on the host (HBM)
        c["bap_stats"] = []
    store, t0 = [], time.time()
    if store_dir and store_dir != "pack4":
        os.makedirs(store_dir, exist_ok=True)
    from q.serve_core import layer_fn
    for i, (gdef, st) in enumerate(c["layer_defs"]):
        if i >= c.get("ptq_max_layers", 10 ** 9):   # bapdiag: lines build only the first layers
            break
        t1 = time.time()
        st_dev = jax.device_put(st, dev)
        if opt["bap"]:
            fn_fp = layer_fn(c, i, gdef, st_dev)
            ys_fp = [np.asarray(fn_fp(st_dev, jax.device_put(x, dev), pos, am)) for x in xs_fp]
        acc = None
        for x in xs:
            _, s = run(i, st_dev, x, pos, am, vd)
            acc = add_stats(acc, s)
        lins = {path_str(p): w for p, w in jax.tree_util.tree_leaves_with_path(st_dev.to_pure_dict())
                if type_of(path_str(p))}
        new, extra = {}, {}
        with jax.default_matmul_precision("highest"):   # quantization math only, not the forward
            if opt["base"] in ("rtn", "gptq"):
                for k, w in lins.items():
                    t = type_of(k); w2 = to_kn(w, t).astype(jnp.float32)
                    Hx, act = hessian_of(acc[t])
                    K = w2.shape[0]; ex = {}
                    if _on(opt["had"], t):
                        h = had_block(K); w2 = rot_k(w2, h); ex["h"] = h
                        if opt["base"] == "gptq":
                            Hx = rot_k(rot_k(Hx, h).T, h).T   # R^T H R with R = blockdiag(H_h), symmetric
                        act = None   # rotated inputs: channel magnitudes no longer apply
                    keep = None
                    if opt["orow"] is not None and _on(opt["orow"][1], t) and act is not None:
                        n_keep = max(1, int(round(opt["orow"][0] * K)))
                        idx = np.sort(np.argsort(-np.asarray(act))[:n_keep])
                        keep = np.zeros((K,), bool); keep[idx] = True
                        c["ptq_extra"]["kept_rows"] += n_keep * w2.shape[1]
                    c["ptq_extra"]["numel"] += int(np.prod(w2.shape))
                    if opt["base"] == "rtn":
                        out, S = rtn_kn(w2, fmt) if keep is None else rtn_kn_keep(w2, jnp.asarray(keep), fmt)
                    else:
                        out, S = gptq(w2, Hx, fmt, scales=True, keep=None if keep is None else jnp.asarray(keep))
                    if keep is not None:
                        ex["rows"] = (idx.astype(np.int32), np.asarray(out[idx]).astype(jnp.bfloat16))
                        out = jnp.where(jnp.asarray(keep)[:, None], 0.0, out)
                    new[k] = (out, S, None); extra[k] = ex or None
            elif opt["base"] == "awq":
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
        if opt["bap"]:
            del acc; acc = None
            new, bst = blockap.train_layer(c, i, gdef, st_dev, new, xs, ys_fp, b, log=log,
                                           hs={k: (extra.get(k) or {}).get("h") for k in new})
            c["bap_stats"].append(bst)
        lay = {}
        for k, (out, S, cs) in new.items():
            code = np.asarray(half_codes(out, S, b))
            if store_dir == "pack4":
                code = pack4(code, b or code.shape[0])
                if not isinstance(code, (Packed4, Packed4Blk)) and fallback_dir:   # int4 asym: up to 31 levels
                    os.makedirs(fallback_dir, exist_ok=True)
                    f = os.path.join(fallback_dir, f"{i}_{len(lay)}.npy"); np.save(f, code)
                    code = np.load(f, mmap_mode="r")
            elif store_dir:
                f = os.path.join(store_dir, f"{i}_{len(lay)}.npy"); np.save(f, code)
                code = np.load(f, mmap_mode="r")
            S16 = np.asarray(jnp.asarray(S, jnp.bfloat16))   # grid scales are bf16, E8M0 or E4M3: exact
            Sn = S16 if np.array_equal(S16.astype(np.float32), np.asarray(S)) else np.asarray(S)
            lay[k] = (code, Sn,
                      None if cs is None else np.asarray(cs), type_of(k), tuple(lins[k].shape), extra.get(k))
        store.append(lay)
        st_q = apply_layer(st_dev, lay, b)
        fn = layer_fn(c, i, gdef, st_q)
        xs = [fn(st_q, x, pos, am) for x in xs]
        jax.block_until_ready(xs)
        if opt["bap"]:
            xs_fp = ys_fp; del ys_fp
        del st_dev, st_q, acc, new
        if i % 8 == 0 or i == len(c["layer_defs"]) - 1:
            log(f"ptq {method} {fmt} layer {i} {time.time() - t1:.1f}s total {time.time() - t0:.0f}s")
    return store, b
