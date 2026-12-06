"""P32 (Part 3 Phase 1 probe, TPU v5e): decode matmul latency at Gemma 4 12B's linear shapes.

Per shape (K, N) and batch M in {1, 8}: XLA paths (bf16; int8 and int4 per channel; int4 g128 asym
dequantize-then-dot and per-block dot) against the first-cut Pallas kernel (q/w4kernel.py, two
weight carriers, a few tile sizes), plus the online block Hadamard of Part 2's recipe (block
256 for K = 3840, 1024 otherwise) on its own and in front of the int4 matmul.
L distinct weights in a scan (as P10), median of 3 runs x 20 calls, ms per weight. One JSON line
per row in OUT/p32.jsonl, so a cut run keeps what finished.
"""
import itertools, json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, jax, jax.numpy as jnp
from q.w4kernel import BLK, quantize_asym, ref_matmul, prepare, w4_matmul
from q.gptq_awq import had_block, hadamard

OUT = sys.argv[1] if len(sys.argv) > 1 else "runs/p32"; os.makedirs(OUT, exist_ok=True)
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
SHAPES = {"q_kv": (3840, 4096), "q_global": (3840, 8192), "gate_up": (3840, 15360), "o": (4096, 3840),
          "o_global": (8192, 3840), "down": (15360, 3840), "k_global": (3840, 512)}
L = 8
f = open(f"{OUT}/p32.jsonl", "a")
meta = dict(jax=jax.__version__, kind=jax.devices()[0].device_kind)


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
    qs = [quantize_asym(wf[i]) for i in range(L)]
    Q = jnp.stack([a for a, _, _ in qs]); S = jnp.stack([b for _, b, _ in qs]); Z = jnp.stack([c for _, _, c in qs])
    W16 = wf.astype(jnp.bfloat16)
    s8 = jnp.max(jnp.abs(wf), axis=1, keepdims=True) / 127
    W8 = jnp.round(wf / s8).astype(jnp.int8); s8 = s8.astype(jnp.bfloat16)
    s4 = jnp.max(jnp.abs(wf), axis=1, keepdims=True) / 7
    W4 = jnp.round(wf / s4).astype(jnp.int4); s4 = s4.astype(jnp.bfloat16)
    del wf
    Q4 = Q.astype(jnp.uint4)
    ZS = (S.astype(jnp.float32) * Z.astype(jnp.float32)).astype(jnp.bfloat16)
    h = had_block(K); H = hadamard(h).astype(jnp.bfloat16)
    nb = K // BLK
    for M in (1, 8):
        x = jax.random.normal(kx, (M, K), jnp.bfloat16)
        y_ref = ref_matmul(x, Q[0], S[0], Z[0])
        base = dict(shape=name, K=K, N=N, M=M)

        def deq(q, s, z):
            return ((q.astype(jnp.bfloat16).reshape(nb, BLK, N) - z[:, None]) * s[:, None]).reshape(K, N)

        def blockdot(xx, q, s, z):
            part = jnp.einsum("mkb,kbn->mkn", xx.reshape(M, nb, BLK), q.astype(jnp.bfloat16).reshape(nb, BLK, N),
                              preferred_element_type=jnp.float32)
            xs = xx.astype(jnp.float32).reshape(M, nb, BLK).sum(-1)
            return ((part * s.astype(jnp.float32)[None]).sum(1) - xs @ (s.astype(jnp.float32) * z.astype(jnp.float32))).astype(jnp.bfloat16)

        def rot(xx):
            return jnp.einsum("mbi,ij->mbj", xx.reshape(M, K // h, h), H).reshape(M, K)

        variants = [
            ("bf16", lambda w: x @ w, (W16,), K * N * 2),
            ("int8_pc", lambda w, s: (x @ w.astype(jnp.bfloat16)) * s[0], (W8, s8), K * N + N * 2),
            ("int4_pc", lambda w, s: (x @ w.astype(jnp.bfloat16)) * s[0], (W4, s4), K * N / 2 + N * 2),
            ("int4a_g128_deq", lambda q, s, z: x @ deq(q, s, z), (Q4, S, Z), K * N / 2 + nb * N * 4),
            ("int4a_g128_blockdot", lambda q, s, z: blockdot(x, q, s, z), (Q4, S, Z), K * N / 2 + nb * N * 4),
            ("noop", lambda w: x + w[0, :1].astype(jnp.bfloat16), (W16[:, :1, :1],), 0),
            ("hadamard_only", lambda w: rot(x) + w[0, :1].astype(jnp.bfloat16), (W16[:, :1, :1],), 0),
            ("int4a_g128_blockdot+had", lambda q, s, z: blockdot(rot(x), q, s, z), (Q4, S, Z), K * N / 2 + nb * N * 4),
        ]
        tks = [t for t in sorted({1024, 2048, K}) if K % t == 0 and (t // BLK % 8 == 0 or t == K) and t <= 4096]
        for carrier, tn, tk in itertools.product(("u4", "i32n"), (1024, 2048, 512), tks):
            if N % tn or (carrier == "i32n" and tn < 1024) or (carrier == "u4" and tn == 512 and N % 1024 == 0):
                continue
            wc = Q4 if carrier == "u4" else jnp.stack([prepare(Q[i], S[i], Z[i], "i32n", tn)[0] for i in range(L)])
            variants.append((f"pallas_{carrier}_tk{tk}_tn{tn}",
                             lambda w, s, zs, c=carrier, tk=tk, tn=tn: w4_matmul(x, w, s, zs, carrier=c, tk=tk, tn=tn),
                             (wc, S, ZS), K * N / 2 + nb * N * 4))
        for vname, fn, args, nbytes in variants:
            try:
                ms, runs, out = timed(fn, args)
                r = dict(base, variant=vname, ms=ms, ms_runs=runs, gbps=nbytes / ms / 1e6 if nbytes else None)
                if vname.startswith(("int4a", "pallas")) and "had" not in vname:
                    y = out[0].astype(jnp.float32)
                    r["rel_err"] = float(jnp.linalg.norm(y - y_ref) / jnp.linalg.norm(y_ref))
                row(**r)
            except Exception as e:
                row(**base, variant=vname, error=f"{type(e).__name__}: {str(e)[:400]}")
                traceback.print_exc()
print("done", flush=True)
