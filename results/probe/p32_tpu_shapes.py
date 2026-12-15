"""P32 (Part 3 Phase 1 probe; v2 after plan review P8: each scan step gets its own activation, so
nothing that depends only on x can be hoisted out of the loop, and XLA's int4 g128 at batch 1 is
also timed with the batch padded to 8 rows, as the kernel pads it, TPU v5e): decode matmul latency at Gemma 4 12B's linear shapes.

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
TNS = tuple(int(t) for t in os.environ.get("P32_TN", "1024,2048,512").split(","))  # 1280,1920,3840 for N = 3840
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
        X = jax.random.normal(kx, (L, M, K), jnp.bfloat16)
        x = X[0]
        y_ref = ref_matmul(x, Q[0], S[0], Z[0])
        base = dict(shape=name, K=K, N=N, M=M)

        def deq(q, s, z):
            return ((q.astype(jnp.bfloat16).reshape(nb, BLK, N) - z[:, None]) * s[:, None]).reshape(K, N)

        def blockdot(xx, q, s, z):
            m = xx.shape[0]
            part = jnp.einsum("mkb,kbn->mkn", xx.reshape(m, nb, BLK), q.astype(jnp.bfloat16).reshape(nb, BLK, N),
                              preferred_element_type=jnp.float32)
            xs = xx.astype(jnp.float32).reshape(m, nb, BLK).sum(-1)
            return ((part * s.astype(jnp.float32)[None]).sum(1) - xs @ (s.astype(jnp.float32) * z.astype(jnp.float32))).astype(jnp.bfloat16)

        def rot(xx):
            return jnp.einsum("mbi,ij->mbj", xx.reshape(M, K // h, h), H).reshape(M, K)

        def pad8(xx):
            return jnp.pad(xx, ((0, 8 - xx.shape[0]), (0, 0)))

        variants = [
            ("bf16", lambda xx, w: xx @ w, (X, W16), K * N * 2),
            ("int8_pc", lambda xx, w, s: (xx @ w.astype(jnp.bfloat16)) * s[0], (X, W8, s8), K * N + N * 2),
            ("int4_pc", lambda xx, w, s: (xx @ w.astype(jnp.bfloat16)) * s[0], (X, W4, s4), K * N / 2 + N * 2),
            ("int4a_g128_deq", lambda xx, q, s, z: xx @ deq(q, s, z), (X, Q4, S, Z), K * N / 2 + nb * N * 4),
            ("int4a_g128_blockdot", lambda xx, q, s, z: blockdot(xx, q, s, z), (X, Q4, S, Z), K * N / 2 + nb * N * 4),
            ("noop", lambda xx: xx * 2, (X,), 0),
            ("hadamard_only", lambda xx: rot(xx), (X,), 0),
            ("int4a_g128_blockdot+had", lambda xx, q, s, z: blockdot(rot(xx), q, s, z), (X, Q4, S, Z), K * N / 2 + nb * N * 4),
        ]
        if M == 1:
            variants += [
                ("int4a_g128_deq_pad8", lambda xx, q, s, z: (pad8(xx) @ deq(q, s, z))[:1], (X, Q4, S, Z), K * N / 2 + nb * N * 4),
                ("int4a_g128_blockdot_pad8", lambda xx, q, s, z: blockdot(pad8(xx), q, s, z)[:1], (X, Q4, S, Z), K * N / 2 + nb * N * 4),
                ("int4a_g128_blockdot_pad8+had", lambda xx, q, s, z: blockdot(pad8(rot(xx)), q, s, z)[:1], (X, Q4, S, Z), K * N / 2 + nb * N * 4)]
        tks = [t for t in sorted({1024, 2048, K}) if K % t == 0 and (t // BLK % 8 == 0 or t == K) and t <= 4096]
        for carrier, tn, tk in itertools.product(("u4", "i32n"), TNS, tks):
            if N % tn or (carrier == "i32n" and tn < 1024) or (carrier == "i32n" and (tn // 8) % 128) or (carrier == "u4" and tn == 512 and N % 1024 == 0):
                continue
            wc = Q4 if carrier == "u4" else jnp.stack([prepare(Q[i], S[i], Z[i], "i32n", tn)[0] for i in range(L)])
            variants.append((f"pallas_{carrier}_tk{tk}_tn{tn}",
                             lambda xx, w, s, zs, c=carrier, tk=tk, tn=tn: w4_matmul(xx, w, s, zs, carrier=c, tk=tk, tn=tn),
                             (X, wc, S, ZS), K * N / 2 + nb * N * 4))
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
