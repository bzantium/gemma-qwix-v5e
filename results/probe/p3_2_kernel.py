"""P3-2 (H10): kernel steps per shape on TPU v5e, P32 v2 harness (L = 8 distinct weights in a scan,
each step its own activation, median of 3 runs x 20 calls, ms per weight).

  python results/probe/p3_2_kernel.py OUT STEP VARIANTS [SHAPES]

VARIANTS: comma list of `b:conv:tk:tn[:s3]` (s3: scales stored per grid step, any tk) for q/w4kernel.py w4mm (b in 128/32/0, conv f32|magic, tk/tn 0 =
q/decode.pick_tiles), or `v0` (P32's first cut, best tiles), plus baselines `noop`, `bf16`, `int8pc`,
`int4pc` (XLA) and `had` (online rotation alone). Each row records STEP (the journey label), so the
running chart reads from one JSONL. Every kernel row is checked against the float reference first.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, jax, jax.numpy as jnp
from q.w4kernel import quantize, ref, prepare2, w4mm, quantize_asym, prepare, w4_matmul
from q.gptq_awq import had_block, hadamard
from q.decode import pick_tiles

OUT, STEP, VARS = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else None
os.makedirs(OUT, exist_ok=True)
SHAPES = {"q_kv": (3840, 4096), "q_global": (3840, 8192), "gate_up": (3840, 15360), "o": (4096, 3840),
          "o_global": (8192, 3840), "down": (15360, 3840), "k_global": (3840, 512)}
L = 8
f = open(f"{OUT}/p3_2.jsonl", "a")
meta = dict(jax=jax.__version__, kind=jax.devices()[0].device_kind, step=STEP)


def timed(fn, args):
    jf = jax.jit(lambda *a: jax.lax.scan(lambda c, w: (c, fn(*w)), None, a)[1])
    out = jax.block_until_ready(jf(*args))
    for _ in range(2): jax.block_until_ready(jf(*args))
    runs = []
    for _ in range(3):
        ts = []
        for _ in range(20):
            t0 = time.perf_counter(); jax.block_until_ready(jf(*args)); ts.append(time.perf_counter() - t0)
        runs.append(float(np.median(ts)) * 1e3 / L)
    return float(np.median(runs)), runs, out


def row(**r):
    r.update(meta); f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)


for name, (K, N) in SHAPES.items():
    if ONLY and name not in ONLY: continue
    kx, kw = jax.random.split(jax.random.key(1))
    wf = jax.random.normal(kw, (L, K, N), jnp.float32) * 0.02
    for M in (1, 8):
        X = jax.random.normal(kx, (L, M, K), jnp.bfloat16)
        base = dict(shape=name, K=K, N=N, M=M)
        for v in VARS:
            try:
                if v == "noop":
                    ms, runs, _ = timed(lambda x: x[:, :1], (X,)); row(**base, variant=v, ms=ms, runs=runs); continue
                if v == "had":
                    h = had_block(K); H = hadamard(h).astype(jnp.bfloat16)
                    ms, runs, _ = timed(lambda x: jnp.einsum("mbi,ij->mbj", x.reshape(M, K // h, h), H).reshape(M, K), (X,))
                    row(**base, variant=v, ms=ms, runs=runs); continue
                if v == "bf16":
                    W = wf.astype(jnp.bfloat16)
                    ms, runs, _ = timed(lambda x, w: x @ w, (X, W)); del W
                    row(**base, variant=v, ms=ms, runs=runs, bytes=K * N * 2); continue
                if v in ("int8pc", "int4pc"):
                    qm, dt = (127, jnp.int8) if v == "int8pc" else (7, jnp.int4)
                    s = jnp.max(jnp.abs(wf), axis=1, keepdims=True) / qm
                    W = jnp.round(wf / s).astype(dt); s = s.astype(jnp.bfloat16)
                    ms, runs, _ = timed(lambda x, w, s: ((x @ w.astype(jnp.bfloat16)) * s).astype(jnp.bfloat16), (X, W, s))
                    del W
                    row(**base, variant=v, ms=ms, runs=runs, bytes=K * N * (1 if v == "int8pc" else 0.5)); continue
                if v == "g128x":   # XLA int4 g128 asym, best of the P32 v2 paths per shape (q/decode.py)
                    from q.decode import _g128x
                    qs = [quantize(wf[i], 128, False) for i in range(L)]
                    Q4 = jnp.stack([q.astype(jnp.uint4) for q, _, _ in qs]); S = jnp.stack([s for _, s, _ in qs]); Z = jnp.stack([z for _, _, z in qs])
                    ms, runs, _ = timed(lambda x, q, s, z: _g128x(x, q, s, z, K, N), (X, Q4, S, Z)); del Q4
                    row(**base, variant=v, ms=ms, runs=runs, bytes=K * N * 0.5 + S[0].size * 4); continue
                if v == "v0":
                    best = None
                    for tn in (1024, 2048):
                        tk = K if (K // 128) % 8 else 2048 if K % 2048 == 0 else 1024
                        if N % tn: continue
                        qs = [quantize_asym(wf[i]) for i in range(L)]
                        ws = [prepare(q, s, z, "i32n", tn) for q, s, z in qs]
                        Wc, S, ZS = (jnp.stack([w[j] for w in ws]) for j in range(3))
                        ms, runs, _ = timed(lambda x, w, s, zs: w4_matmul(x, w, s, zs, carrier="i32n", tk=tk, tn=tn), (X, Wc, S, ZS))
                        if best is None or ms < best[0]: best = (ms, runs, tk, tn)
                    row(**base, variant=v, ms=best[0], runs=best[1], tk=best[2], tn=best[3]); continue
                parts = v.split(":"); s3 = "s3" in parts[4:]
                probe = next((x for x in parts[4:] if x in ("unpack", "dot", "dotT", "fullT")), "")
                z8 = "z8" in parts[4:]; nbuf = next((int(x[3:]) for x in parts[4:] if x.startswith("buf")), 2)
                b, conv, tk, tn = parts[:4]; b, tk, tn = int(b), int(tk), int(tn)
                if not tk or not tn:
                    tk0, tn0 = pick_tiles(K, N, b, conv); tk, tn = tk or tk0, tn or tn0
                qs = [quantize(wf[i], b, b == 32) for i in range(L)]
                ws = [prepare2(q, s, z, b, conv, tk, tn, s3=s3, z8=z8) for q, s, z in qs]
                Wc, S, ZS = (jnp.stack([w[j] for w in ws]) for j in range(3))
                if probe: err = None
                else:
                  y = w4mm(X[0], Wc[0], S[0], ZS[0], b=b, conv=conv, tk=tk, tn=tn, nbuf=nbuf).astype(jnp.float32)
                  y0 = ref(X[0], *qs[0], b)
                  err = float(jnp.linalg.norm(y - y0) / jnp.linalg.norm(y0))
                ms, runs, _ = timed(lambda x, w, s, zs: w4mm(x, w, s, zs, b=b, conv=conv, tk=tk, tn=tn, probe=probe, nbuf=nbuf), (X, Wc, S, ZS))
                nbytes = sum(a.size * (0.5 if a.dtype == jnp.uint4 else a.dtype.itemsize) for a in ws[0])
                row(**base, variant=v, b=b, conv=conv, tk=tk, tn=tn, ms=ms, runs=runs, rel_err=err, bytes=nbytes,
                    GBps=nbytes / ms / 1e6)
                del Wc, S, ZS, ws, qs
            except Exception as e:
                row(**base, variant=v, error=f"{type(e).__name__}: {str(e)[:400]}")
    del wf
