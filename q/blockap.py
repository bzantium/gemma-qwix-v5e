"""P2-5 (H8): Block-AP on top of a PTQ row, block by block, inside the q/ptq.py build.

For layer i, after the PTQ step has put every linear on the int4 g128 asym grid (weights `out`,
block scales S), the layer's linears are trained against the bf16 model:
  student  the layer with weights W through a straight-through quantizer with learned block scales,
           fed the windows as they come out of the already-trained layers 0..i-1 (the quantized
           stream, as in the PTQ build);
  teacher  the bf16 layer fed the bf16 stream (OmniQuant / EfficientQAT Block-AP: the target also
           absorbs the error accumulated before layer i);
  loss     mean squared error of the layer output, over all tokens of the C4 calibration windows.
The grid stays fixed: each (block, column) keeps the 16-level window of integer levels [L, L + 15]
that contains its PTQ codes and 0 (zero point -L in 0..15, as int4 asym stores it), so the trained
layer is a plain int4 g128 asym tensor at the same 4.156 bits, in the same store. W starts at the
PTQ weights and S at the PTQ scales; at the end S is rounded to bf16 (the store's scale dtype) and
the codes re-derived with it.

Stop rule (journal Round 20, fixed before the run): the last eighth of the calibration chunks is
held out; the held-out loss is measured before training and every half epoch; training stops when
it has not improved by at least MIN_REL (relative) for PATIENCE checks in a row, or after
MAX_EPOCHS; the parameters at the best held-out check are kept (the PTQ start if none beat it).
"""
import time
import numpy as np
import jax, jax.numpy as jnp
import optax

from q.calib import from_kn, to_kn, type_of
from q.gptq_awq import rot_k

LR_W, LR_S = 2e-6, 1e-6   # journal Round 34: the single rerun at the rate bapdiag found (was 2e-5, 1e-4)
ACCUM = 1   # windows per optimizer step (gradient accumulation, optax.MultiSteps)
MAX_EPOCHS, PATIENCE, MIN_REL, HOLDOUT = 4, 2, 0.005, 8


def levels_window(out, S, b):
    """Lowest integer level L (K / b, N) of the 16-level window holding the PTQ codes and 0."""
    k = jnp.round(out / jnp.repeat(S, b, axis=0))
    K, N = k.shape
    kb = k.reshape(K // b, b, N)
    return jnp.minimum(jnp.min(kb, axis=1), 0.0)


def fq(W, S, L, b):
    """Straight-through int4 asym fake quant with block scales S (learned, LSQ-style gradient)."""
    Sr = jnp.repeat(S, b, axis=0); Lr = jnp.repeat(L, b, axis=0)
    u = W / Sr
    q = jnp.clip(u + jax.lax.stop_gradient(jnp.round(u) - u), Lr, Lr + 15.0)
    return q * Sr


def finalize(W, S, L, b):
    S16 = S.astype(jnp.bfloat16).astype(jnp.float32)
    Sr = jnp.repeat(S16, b, axis=0); Lr = jnp.repeat(L, b, axis=0)
    return jnp.clip(jnp.round(W / Sr), Lr, Lr + 15.0) * Sr, S16


def _path_str(path):
    s = "/".join(str(getattr(k, "key", getattr(k, "name", k))) for k in path)
    for suf in ("/.value", "/value"):
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


_steps = {}


def _fns(c, i, gdef, st, b, hs):
    key = (str(c["model"].layers[i].attn.attn_type),
           tuple((x.shape, str(x.dtype)) for x in jax.tree_util.tree_leaves(st)), b, tuple(sorted(hs.items())),
           LR_W, LR_S, ACCUM)
    if key in _steps:
        return _steps[key]
    from flax import nnx
    shapes = {_path_str(p): w.shape for p, w in jax.tree_util.tree_leaves_with_path(st.to_pure_dict())}

    def student(params, fixed, st, x, pos, am):
        def sub(p, w):
            k = _path_str(p)
            if k not in params:
                return w
            W, S = params[k]
            w = fq(W, S, fixed[k], b)
            if hs.get(k):   # +had: the store holds Q(H^T W); the layer uses H Q(H^T W)
                w = rot_k(w, hs[k])
            return from_kn(w, type_of(k), shapes[k]).astype(jnp.bfloat16)
        st2 = jax.tree_util.tree_map_with_path(sub, st)
        return nnx.merge(gdef, st2)(x, pos, None, am)[1]

    def loss(params, fixed, st, x, y, pos, am):
        e = student(params, fixed, st, x, pos, am).astype(jnp.float32) - y.astype(jnp.float32)
        return jnp.mean(jnp.sum(e * e, -1))

    opt = optax.multi_transform({"w": optax.adam(LR_W), "s": optax.adam(LR_S)},
                                lambda ps: {k: ("w", "s") for k in ps})
    if ACCUM > 1:
        opt = optax.MultiSteps(opt, every_k_schedule=ACCUM)

    @jax.jit
    def step(params, ost, fixed, st, x, y, pos, am):
        l, g = jax.value_and_grad(loss)(params, fixed, st, x, y, pos, am)
        u, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, u), ost, l

    ev = jax.jit(loss)
    _steps[key] = (opt, step, ev)
    return _steps[key]


def train_layer(c, i, gdef, st_dev, new, xs_q, ys_fp, b, log=print, hs=None):
    """new: {path: (out (K, N) f32 on the grid, S, None)} from the PTQ step; xs_q: student inputs,
    ys_fp: teacher outputs (host numpy is fine: one window goes to the device per step), lists of
    (chunk, T, D) bf16 arrays; hs: {path: Hadamard block} for +had
    tensors (W lives in the rotated space). Returns (new, stats)."""
    hs = {k: h for k, h in (hs or {}).items() if h}
    t0 = time.time()
    ch, T = xs_q[0].shape[:2]
    valid = jnp.ones((1, T), bool); su = c["su"]
    pos = jax.device_put(su.build_positions_from_mask(valid), c["tpu"])
    am = jax.device_put(su.make_causal_attn_mask(valid), c["tpu"])
    win = [(j, r) for j in range(len(xs_q)) for r in range(ch)]
    n_hold = max(1, len(xs_q) // HOLDOUT) * ch
    train, hold = win[:-n_hold], win[-n_hold:]
    params = {k: (out.astype(jnp.float32), S.astype(jnp.float32)) for k, (out, S, _) in new.items()}
    fixed = {k: levels_window(out, S, b) for k, (out, S, _) in new.items()}
    opt, step, ev = _fns(c, i, gdef, st_dev, b, hs)
    ost = opt.init(params)
    get = lambda L, j, r: L[j][r:r + 1]
    held = lambda p: float(np.mean([float(ev(p, fixed, st_dev, get(xs_q, j, r), get(ys_fp, j, r), pos, am))
                                    for j, r in hold]))
    best_l = l0 = held(params); best = None; bad = 0; hist = [l0]; steps = 0   # None: the PTQ start
    tr = []   # mean training loss per half epoch (does the student fit its own windows at all?)
    rng = np.random.default_rng(i)
    half = max(1, len(train) // 2)
    stop = False
    for e in range(MAX_EPOCHS):
        perm = rng.permutation(len(train))
        for part in (perm[:half], perm[half:]):
            if len(part) == 0:
                continue
            acc = []
            for o in part:
                j, r = train[o]
                params, ost, lo = step(params, ost, fixed, st_dev, get(xs_q, j, r), get(ys_fp, j, r), pos, am)
                acc.append(lo); steps += 1
            tr.append(float(np.mean([float(v) for v in acc])))
            l = held(params); hist.append(l)
            if l < best_l * (1 - MIN_REL):
                best_l, best, bad = l, jax.device_get(params), 0   # best copy on the host (HBM)
            else:
                bad += 1
                if l < best_l:
                    best_l, best = l, jax.device_get(params)
                if bad >= PATIENCE:
                    stop = True; break
        if stop:
            break
    out = {}
    if best is None:
        best = {k: (o.astype(jnp.float32), S.astype(jnp.float32)) for k, (o, S, _) in new.items()}
    del params, ost
    for k, (W, S) in best.items():
        W, S = jnp.asarray(W), jnp.asarray(S)
        q, S16 = finalize(W, S, fixed[k], b)
        out[k] = (q, S16, None)
    stats = dict(layer=i, held_start=l0, held_best=best_l, rel=best_l / l0, checks=len(hist) - 1, steps=steps,
                 held=[round(h, 6) for h in hist], train=[round(t, 6) for t in tr],
                 s=round(time.time() - t0, 1))
    if i % 8 == 0 or i == len(c["layer_defs"]) - 1:
        log(f"bap layer {i} held {l0:.4g} -> {best_l:.4g} ({best_l / l0:.3f}) checks {[round(h, 4) for h in hist]} "
            f"train {[round(t, 4) for t in tr]} steps {steps} {stats['s']}s")
    return out, stats
