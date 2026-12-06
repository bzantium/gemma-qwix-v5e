"""P3-4 (rotation, paired) and P3-6 (kernel = XLA path, end to end) on Gemma 4 12B, one host load.

  python results/probe/p3_4_6.py OUT KL_WINDOWS_DIR [extra kinds for P3-1, e.g. k32] [--only6]

P3-4: the kernel without and with Part 2's online rotation, alternated 3 times (k128, k128+had,
k128, ...), batch 1 and 8, 256-token prompt, 128 decoded tokens, median of 3 runs each; the pairing
cancels drift between rebuilds. P3-6: on the 64 chat windows of Part 2's KL set (512 tokens, padding
masked), full-sequence logits of the kernel (k128) and the XLA dequantize path (g128x) with the same
RTN codes: mean token KL(xla || kernel), greedy-token agreement, and the XLA path against itself
(second build) as the run-to-run reference. KL over the XLA run's top-64 tokens plus a tail bucket
(one model resident at a time; two int4 models and full logits would not fit 15.75 GiB). Pass (plan P3-6): KL under 5% of the recipe's KL
(0.046) and agreement at least the XLA run-to-run agreement. JSON lines in OUT/p3_4_6.jsonl.
"""
import dataclasses, gc, json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, jax, jax.numpy as jnp
from flax import nnx

OUT, WIN = sys.argv[1], sys.argv[2]
ONLY6 = "--only6" in sys.argv
ARGS = [a for a in sys.argv[3:] if not a.startswith("--")]
EXTRA = ARGS[0].split(",") if ARGS else []
os.makedirs(OUT, exist_ok=True)
f = open(os.path.join(OUT, "p3_4_6.jsonl"), "a")

import huggingface_hub as hf
from tunix.models.gemma4 import model as ml, params_safetensors as pl
from tunix.sft import utils as su
from q import decode as dq

tpu, cpu = jax.devices()[0], jax.devices("cpu")[0]
d = hf.snapshot_download("google/gemma-4-12B-it", allow_patterns=["*.json", "*.safetensors"])
cfg = dataclasses.replace(ml.ModelConfig.gemma4_12b(), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16,
                          use_flash_attention=False, use_sliding_window_kv_cache=True)
t0 = time.time()
host = pl.create_model_from_safe_tensors(d, cfg, jax.sharding.Mesh(np.array([cpu]).reshape(1, 1), ("fsdp", "tp")), dtype=jnp.bfloat16)
gdef, hstate = nnx.split(host)
del host
meta = dict(jax=jax.__version__, kind_dev=tpu.device_kind, host_load_s=round(time.time() - t0), ring_cache=True)
print("loaded", meta, flush=True)


def row(**r):
    r.update(meta); f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r)[:600], flush=True)


def build(kind, had=False):
    m = nnx.merge(gdef, hstate, copy=True)
    nb = dq.quantize_model(m, kind, had=had, device=tpu)
    jax.block_until_ready(nnx.state(m))
    return m, nb


def free():
    gc.collect(); jax.clear_caches()


# ---------- P3-4: rotation, paired ----------
for rep in range(0 if ONLY6 else 3):
    for spec in ("k128", "k128+had"):
        try:
            m, nb = build("k128", had=spec.endswith("+had"))
            for B in (1, 8):
                ms, _ = dq.bench_decode(m, B, 256, 128, 512)
                row(part="P3-4", spec=spec, rep=rep, batch=B, tokens_per_s=B * 1e3 / ms["ms_per_token"], **ms)
        except Exception as e:
            traceback.print_exc(); row(part="P3-4", spec=spec, rep=rep, error=f"{type(e).__name__}: {str(e)[:400]}")
        m = None; free()

# ---------- P3-6: kernel vs XLA dequantize path, end to end ----------
w = np.load(os.path.join(WIN, "windows.npy")).astype(np.int32)
valid = np.load(os.path.join(WIN, "amask.npy")) > 0 if os.path.exists(os.path.join(WIN, "amask.npy")) else np.ones((w.shape[0], w.shape[1] - 1), bool)


TOPK = 64


def run_topk(m, bs=2):
    """Per valid token: top-64 log-probs and ids of m (host), one model resident at a time."""
    gd, st = nnx.split(m)

    @jax.jit
    def fwd(st, t):
        mm = nnx.merge(gd, st)
        mask = jnp.ones_like(t, dtype=jnp.bool_)
        lg, _ = mm(t, su.build_positions_from_mask(mask), None, su.make_causal_attn_mask(mask))
        lp = jax.nn.log_softmax(lg.astype(jnp.float32), -1)
        v, i = jax.lax.top_k(lp, TOPK)
        return v, i, lp
    vs, ids = [], []
    for k in range(0, w.shape[0], bs):
        v, i, _ = fwd(st, jnp.asarray(w[k:k + bs, :-1]))
        vs.append(np.asarray(v)); ids.append(np.asarray(i))
    return np.concatenate(vs), np.concatenate(ids), (gd, st, fwd)


def kl_against(ref_v, ref_i, m, bs=2):
    """KL(ref || m) over ref's top-64 plus one tail bucket, greedy agreement, valid tokens only."""
    gd, st = nnx.split(m)

    @jax.jit
    def fwd(st, t, ri):
        mm = nnx.merge(gd, st)
        mask = jnp.ones_like(t, dtype=jnp.bool_)
        lg, _ = mm(t, su.build_positions_from_mask(mask), None, su.make_causal_attn_mask(mask))
        lp = jax.nn.log_softmax(lg.astype(jnp.float32), -1)
        return jnp.take_along_axis(lp, ri, -1), jnp.argmax(lp, -1)
    kls, agree, n = [], 0, 0
    for k in range(0, w.shape[0], bs):
        ri = ref_i[k:k + bs]
        g, am = fwd(st, jnp.asarray(w[k:k + bs, :-1]), jnp.asarray(ri))
        g, am = np.asarray(g, np.float64), np.asarray(am)
        rv = ref_v[k:k + bs].astype(np.float64)
        pa = np.exp(rv); ta = np.clip(1 - pa.sum(-1), 1e-12, 1); tb = np.clip(1 - np.exp(g).sum(-1), 1e-12, 1)
        kl = (pa * (rv - g)).sum(-1) + ta * (np.log(ta) - np.log(tb))
        v = valid[k:k + bs]
        kls.append(kl[v]); agree += int(((ri[..., 0] == am))[v].sum()); n += int(v.sum())
    kls = np.concatenate(kls)
    return dict(kl_mean=float(kls.mean()), kl_p99=float(np.percentile(kls, 99)), agree=agree / n, tokens=n)


try:
    xa, _ = build("g128x")
    ref_v, ref_i, _ = run_topk(xa); xa = None; free()
    xb, _ = build("g128x")
    rr = kl_against(ref_v, ref_i, xb); xb = None; free()
    row(part="P3-6", pair="xla vs xla (rebuild)", **rr)
    kk, _ = build("k128")
    r = kl_against(ref_v, ref_i, kk); kk = None; free()
    ok = r["kl_mean"] < 0.05 * 0.046 and r["agree"] >= rr["agree"]
    row(part="P3-6", pair="xla vs kernel", **r, pass_rule="kl < 0.0023 and agree >= xla rebuild agree", passed=bool(ok))
except Exception as e:
    traceback.print_exc(); row(part="P3-6", error=f"{type(e).__name__}: {str(e)[:400]}")
free()

# P3-4: the kernel at int8's largest 8k batch (8), so the two formats compare at equal batch and context
try:
    m, nb = build("k128")
    ms, _ = dq.bench_decode(m, 8, 256, 128, 8192)
    row(part="P3-4", spec="k128", batch=8, ctx=8192, tokens_per_s=8 * 1e3 / ms["ms_per_token"], **ms)
except Exception as e:
    traceback.print_exc(); row(part="P3-4", spec="k128", batch=8, ctx=8192, error=f"{type(e).__name__}: {str(e)[:400]}")
m = None; free()

for spec in EXTRA:   # P3-1 rows that failed in the first process
    try:
        m, nb = build(spec.split("+")[0], had=spec.endswith("+had"))
        st = tpu.memory_stats()
        for B in (1, 8):
            ms, toks = dq.bench_decode(m, B, 256, 128, 512)
            row(part="P3-1", spec=spec, batch=B, tokens_per_s=B * 1e3 / ms["ms_per_token"], **ms,
                hbm_after_load_GiB=st["bytes_in_use"] / 2**30, linear_bytes=nb, linear_GiB=sum(nb.values()) / 2**30)
    except Exception as e:
        traceback.print_exc(); row(part="P3-1", spec=spec, error=f"{type(e).__name__}: {str(e)[:400]}")
    m = None; free()
print("done", flush=True)
