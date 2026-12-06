"""P3-1 / P3-4: resident decode of Gemma 4 12B (text) on one TPU v5e, every linear layer in one
storage format (q/decode.py), Tunix's KV cache with `use_sliding_window_kv_cache=True`.

  python results/probe/p3_1_decode.py OUT KINDS [--maxbatch]

KINDS: comma list of q/decode.py kinds, `+had` for Part 2's online rotation (e.g.
int8pc,int4pc,g128x,k128,k128+had,kpc,k32; a `!mb` suffix runs --maxbatch for that kind only). Per kind: weights from the host copy of the bf16 model,
quantized with RTN on the chip (codes don't change speed; brief, Gate A), then batch 1 and 8, a
256-token prompt, 128 greedy decoded tokens, median of 3 runs after a warm-up (ms per token), HBM in
use and peak, bytes per linear type, and the first 32 greedy tokens (random-token prompts with near-flat logits, so
not an agreement test; P3-6 is). --maxbatch adds P3-4's
largest batch at 8k context (cache 8192, doubling then bisecting until allocation fails) and its
tokens/s. One JSON line per (kind, batch) in OUT/p3_1.jsonl.
"""
import dataclasses, gc, json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, jax, jax.numpy as jnp
from flax import nnx

OUT, KINDS = sys.argv[1], sys.argv[2].split(",")
MAXB = "--maxbatch" in sys.argv
os.makedirs(OUT, exist_ok=True)
f = open(os.path.join(OUT, "p3_1.jsonl"), "a")

import huggingface_hub as hf
from tunix.models.gemma4 import model as ml, params_safetensors as pl
from q import decode as dq

tpu, cpu = jax.devices()[0], jax.devices("cpu")[0]
d = hf.snapshot_download("google/gemma-4-12B-it", allow_patterns=["*.json", "*.safetensors"])
cfg = dataclasses.replace(ml.ModelConfig.gemma4_12b(), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16,
                          use_flash_attention=False, use_sliding_window_kv_cache=True)
t0 = time.time()
host = pl.create_model_from_safe_tensors(d, cfg, jax.sharding.Mesh(np.array([cpu]).reshape(1, 1), ("fsdp", "tp")), dtype=jnp.bfloat16)
gdef, hstate = nnx.split(host)
del host
meta = dict(jax=jax.__version__, kind_dev=tpu.device_kind, host_load_s=round(time.time() - t0), ring_cache=True,
            prompt=256, new=128)
print("loaded", meta, flush=True)


def row(**r):
    r.update(meta); f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r)[:600], flush=True)


def fits(model, batch, cache, prompt=256, n=16):
    try:
        ms, _ = dq.bench_decode(model, batch, prompt, n, cache, reps=1)
        return ms
    except Exception as e:
        if "RESOURCE_EXHAUSTED" in str(e) or "memory" in str(e).lower():
            return None
        raise


for spec in KINDS:
    mb = MAXB or spec.endswith("!mb")
    spec = spec.removesuffix("!mb")
    kind, had = spec.split("+")[0], spec.endswith("+had")
    try:
        model = nnx.merge(gdef, hstate, copy=True)       # fresh modules over the host arrays
        t1 = time.time()
        nbytes = dq.quantize_model(model, kind, had=had, device=tpu)
        jax.block_until_ready(nnx.state(model))
        build_s = time.time() - t1
        st = tpu.memory_stats()
        after_load = dict(hbm_after_load_GiB=st["bytes_in_use"] / 2**30, hbm_limit_GiB=st["bytes_limit"] / 2**30,
                          linear_bytes=nbytes, linear_GiB=sum(nbytes.values()) / 2**30, build_s=round(build_s))
        for B in (1, 8):
            ms, toks = dq.bench_decode(model, B, 256, 128, 512)
            row(spec=spec, batch=B, tokens_per_s=B * 1e3 / ms["ms_per_token"], **ms, **after_load,
                greedy=toks[:, :32].tolist())
        if mb:   # largest batch at 8k context: double, then bisect between the last fit and first failure
            lo, hi, b = 0, None, 8
            while hi is None and b <= 512:
                r = fits(model, b, 8192)
                if r is None: hi = b
                else: lo, last = b, r; b *= 2
            while hi is not None and hi - lo > max(1, lo // 8):
                mid = (lo + hi) // 2
                r = fits(model, mid, 8192)
                if r is None: hi = mid
                else: lo, last = mid, r
            row(spec=spec, batch=lo, ctx=8192, maxbatch=True, tokens_per_s=lo * 1e3 / last["ms_per_token"] if lo else 0,
                ms_per_token=last["ms_per_token"] if lo else None, first_fail=hi, **after_load)
    except Exception as e:
        traceback.print_exc()
        row(spec=spec, error=f"{type(e).__name__}: {str(e)[:500]}")
    model = None
    gc.collect(); jax.clear_caches()
print("done", flush=True)
