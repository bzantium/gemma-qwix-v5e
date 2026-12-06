"""Does TPU default matmul precision hurt qwix's own GPTQ path?

qwix.contrib.gptq_core.compute_hessian is `X @ X.T` and quantize_weight runs its
Cholesky inverse and block updates with the default matmul precision. On TPU an
f32 matmul at the default precision runs as a single bf16 pass. This probe runs
qwix's code as is, once at the default precision and once inside
`jax.default_matmul_precision("highest")`, on synthetic activations:

  gauss     iid N(0, 1)
  gemma     heavy-tailed (Student t, df 4) with per-token log-normal scale, 8
            outlier channels at 50x and 0.5% of tokens carrying 1000x values in
            4 channels (the "massive activation" pattern of Gemma-like models)
  gemma_rot `gemma` after a randomized Walsh-Hadamard rotation (the rotation is
            computed with adds only, so it is exact at any matmul precision)

X is (d, n) with n = 2d tokens, in float32 and in bfloat16 (the dtype a bf16
model hands to GptqCalibrationProvider). Measures, per case:

  hessian   relative Frobenius error of H against the f32 HIGHEST Hessian of
            the same X, and ||H - H_ref||_2 / damp (damp = qwix's 1% of the mean
            diagonal; above 1 positive definiteness is no longer guaranteed)
  chol      whether qwix's damped Cholesky inverse stage (copied from
            quantize_weight, using gptq_core.cholesky_inverse) is finite, at
            percdamp 0.01 and 0.001
  gptq      (d = 2048, eager, under a wall-clock deadline) qwix quantize_weight int4 g128: NaN or not, and the
            output loss ||(W - W_q) X||^2 at HIGHEST, relative to the f32 HIGHEST
            run, plus round-to-nearest for scale

Usage: python p_upstream_precision.py OUT.json [--small]
"""

import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from qwix._src.core import qarray
from qwix.contrib import gptq_core

HI = jax.lax.Precision.HIGHEST
T0 = time.time()
GPTQ_DEADLINE_S = 420  # skip further eager GPTQ runs past this wall time


def fwht(x):
  """Orthonormal Walsh-Hadamard transform along axis 0 (adds only)."""
  d, n = x.shape
  h = 1
  y = x
  while h < d:
    y = y.reshape(d // (2 * h), 2, h, n)
    a, b = y[:, 0], y[:, 1]
    y = jnp.stack([a + b, a - b], axis=1).reshape(d, n)
    h *= 2
  return y / jnp.sqrt(jnp.float32(d))


def make_x(kind, d, n, key):
  k1, k2, k3, k4, k5 = jax.random.split(key, 5)
  if kind == "gauss":
    return jax.random.normal(k1, (d, n), jnp.float32)
  x = jax.random.t(k1, 4.0, (d, n), jnp.float32)
  x = x * jnp.exp(0.5 * jax.random.normal(k2, (1, n)))
  ch = jax.random.choice(k3, d, (8,), replace=False)
  x = x.at[ch].multiply(50.0)
  tok = jax.random.choice(k4, n, (max(1, n // 200),), replace=False)
  ch4 = ch[:4]
  x = x.at[ch4[:, None], tok[None, :]].set(
      1000.0 * jnp.sign(jax.random.normal(k5, (4, tok.shape[0]))))
  if kind == "gemma_rot":
    signs = jnp.sign(jax.random.normal(jax.random.key(7), (d, 1)))
    x = fwht(x * signs)
  return x


hessian_default = jax.jit(gptq_core.compute_hessian)


@jax.jit
def hessian_highest(x):
  with jax.default_matmul_precision("highest"):
    return gptq_core.compute_hessian(x)


def chol_stage(H, percdamp):
  """The Hessian part of qwix quantize_weight, verbatim."""
  H = H.astype(jnp.float32)
  columns = H.shape[0]
  H_diag = jnp.diag(H)
  dead = H_diag == 0
  H = jnp.where(dead & jnp.eye(columns, dtype=bool), 1.0, H)
  damp = percdamp * jnp.mean(H_diag)
  diag = jnp.arange(columns)
  H = H.at[diag, diag].add(damp)
  H = jnp.linalg.cholesky(H)
  H = gptq_core.cholesky_inverse(H)
  H = jnp.linalg.cholesky(H, upper=True)
  return H


chol_default = jax.jit(chol_stage, static_argnums=1)


def _chol_highest(H, percdamp):
  with jax.default_matmul_precision("highest"):
    return chol_stage(H, percdamp)


chol_highest = jax.jit(_chol_highest, static_argnums=1)


@jax.jit
def spec_norm(E):
  """Largest |eigenvalue| of a symmetric matrix by power iteration (HIGHEST)."""
  v = jnp.ones((E.shape[0],), jnp.float32) / jnp.sqrt(E.shape[0])

  def body(_, v):
    w = jnp.dot(E, v, precision=HI)
    nw = jnp.linalg.norm(w)
    return jnp.where(nw > 0, w / jnp.where(nw > 0, nw, 1.0), v)

  v = jax.lax.fori_loop(0, 60, body, v)
  return jnp.abs(jnp.dot(v, jnp.dot(E, v, precision=HI), precision=HI))


@jax.jit
def out_loss(w, wq, x):
  return jnp.sum(jnp.dot(w - wq, x, precision=HI) ** 2)


def finite(a):
  return bool(jnp.all(jnp.isfinite(a)))


def run_case(kind, d, xdtype, do_gptq, rows, key):
  n = 2 * d
  x32 = make_x(kind, d, n, key)
  x = x32.astype(xdtype)
  rec = dict(kind=kind, d=d, n=n, x_dtype=str(jnp.dtype(xdtype)))
  H_ref = hessian_highest(x.astype(jnp.float32))  # exact-ish H of the same X
  ref_norm = jnp.linalg.norm(H_ref)
  damp = 0.01 * jnp.mean(jnp.diag(H_ref))
  diag = jnp.diag(H_ref)
  rec["diag_max_over_mean"] = float(jnp.max(diag) / jnp.mean(diag))
  Hs = {"default": hessian_default(x), "highest": hessian_highest(x)}
  rec["hessian_dtype"] = str(Hs["default"].dtype)
  for p, H in Hs.items():
    E = H.astype(jnp.float32) - H_ref
    rec[f"H_{p}_relerr"] = float(jnp.linalg.norm(E) / ref_norm)
    rec[f"H_{p}_err2_over_damp"] = float(spec_norm(E) / damp)
    del E
  for hp, H in Hs.items():
    for cp, fn in (("default", chol_default), ("highest", chol_highest)):
      for pd in (0.01, 0.001):
        U = fn(H, pd)
        rec[f"chol_H{hp}_C{cp}_pd{pd}_finite"] = finite(U)
        del U
  if do_gptq:
    w = jax.nn.initializers.lecun_normal()(
        jax.random.key(3), (rows, d), jnp.float32)
    how = qarray.HowToQuantize(
        qtype=jnp.int4, channelwise_axes=[0], tiled_axes={1: 128})
    xf = x.astype(jnp.float32)
    deq = lambda q: qarray.dequantize(q).astype(jnp.float32)
    rtn = float(out_loss(w, deq(qarray.quantize(w, how)), xf))
    rec["loss_rtn"] = rtn
    combos = [("default", "default"), ("highest", "highest"),
              ("highest", "default"), ("default", "highest")]
    for hp, gp in combos:
        if time.time() - T0 > GPTQ_DEADLINE_S:
          rec[f"gptq_H{hp}_G{gp}_skipped"] = "deadline"
          continue
        t = time.time()
        if gp == "highest":
          with jax.default_matmul_precision("highest"):
            q, _ = gptq_core.quantize_weight(w, Hs[hp], how)
        else:
          q, _ = gptq_core.quantize_weight(w, Hs[hp], how)
        wq = deq(q)
        ok = finite(wq)
        loss = float(out_loss(w, wq, xf)) if ok else float("nan")
        rec[f"gptq_H{hp}_G{gp}_finite"] = ok
        rec[f"gptq_H{hp}_G{gp}_loss_over_rtn"] = loss / rtn
        rec[f"gptq_H{hp}_G{gp}_s"] = round(time.time() - t, 1)
  del Hs, H_ref, x, x32
  return rec


def main():
  out = sys.argv[1]
  small = "--small" in sys.argv
  print("jax", jax.__version__, jax.devices(), flush=True)
  plan = []
  if small:
    for kind in ("gauss", "gemma", "gemma_rot"):
      for dt in (jnp.float32, jnp.bfloat16):
        plan.append((kind, 256, dt, True, 64))
  else:
    # Hessian and Cholesky stage first (the main question), eager GPTQ last.
    for d in (4096, 16384):
      for kind in ("gauss", "gemma", "gemma_rot"):
        for dt in (jnp.float32, jnp.bfloat16):
          plan.append((kind, d, dt, False, 0))
    for kind in ("gemma_rot", "gemma", "gauss"):
      for dt in (jnp.float32, jnp.bfloat16):
        plan.append((kind, 2048, dt, True, 256))
  recs = []
  t0 = time.time()
  for i, (kind, d, dt, g, rows) in enumerate(plan):
    t = time.time()
    rec = run_case(kind, d, dt, g, rows, jax.random.key(100 + i))
    rec["case_s"] = round(time.time() - t, 1)
    recs.append(rec)
    print(json.dumps(rec), flush=True)
    meta = dict(jax=jax.__version__, devices=str(jax.devices()),
                total_s=round(time.time() - t0, 1))
    with open(out, "w") as f:
      json.dump(dict(meta=meta, cases=recs), f, indent=1)


if __name__ == "__main__":
  main()
