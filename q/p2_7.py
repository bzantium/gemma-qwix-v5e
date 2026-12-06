"""P2-7 (L2): our JAX GPTQ and AWQ (q/gptq_awq.py) against PyTorch ports of the reference code, on
real weights and activations of Gemma 3 270M (CPU), int4 g128 asym.

  ref  (PyTorch venv) load the 270M, capture the inputs of every linear in layers 0, 8 and 17 on
       C4 windows (the same validation shard as q/c4_windows.py, the 270M tokenizer), and run
         - GPTQ: the lazy-batch loop of the GPTQ reference (IST-DASLab gptq, fasterquant with
           groupsize 128, blocksize 128, percdamp 0.01, no act-order) with its min/max quantizer;
         - AWQ: the llm-awq scale search (mean |x|, ratio grid of 20, the max*min normalization,
           the pseudo_quantize_tensor quantizer), with the loss of our implementation (sum over the
           group's linears of the mean squared linear output error; llm-awq scores the whole
           module output instead);
       each in two quantizer modes: "published" (the reference quantizer as written: GPTQ's range
       includes 0, float32 scales) and "matched" (our rule: range = block min..max, scale rounded to
       bf16, the stored dtype of int4a/128/bf16). Writes --dir/l2_ref.npz.
  cmp  (JAX venv) run q/gptq_awq.py on the same W and H (clip search off: the references have none)
       and compare: share of identical codes, relative output error tr(E H E^T) / tr(W H W^T) for
       RTN, reference and ours, AWQ ratio picked and the loss curve. Writes --dir/l2.json.
"""
import argparse, gzip, json, os, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["ref", "cmp"])
p.add_argument("--dir", required=True)
p.add_argument("--repo", default="unsloth/gemma-3-270m-it")
p.add_argument("--layers", default="0,8,17")
p.add_argument("--n", type=int, default=64)
p.add_argument("--seq", type=int, default=512)
p.add_argument("--awq_tokens", type=int, default=4096)
args = p.parse_args()
os.makedirs(args.dir, exist_ok=True)
TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUPS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("o_proj",), ("down_proj",))


# ---------------------------------------------------------------- ref (PyTorch)
def ref_main():
    import torch, transformers, huggingface_hub as hf
    torch.manual_seed(0)
    d = hf.snapshot_download(args.repo, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    tok = transformers.AutoTokenizer.from_pretrained(d)
    model = transformers.AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32).eval()
    f = hf.hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
    docs = [json.loads(l)["text"] for l in gzip.open(f, "rt")]
    rng = np.random.default_rng(0)
    wins = []
    for i in rng.permutation(len(docs)):
        ids = tok(docs[i], add_special_tokens=False)["input_ids"]
        if len(ids) + 1 < args.seq:
            continue
        o = int(rng.integers(0, len(ids) + 1 - args.seq + 1))
        wins.append(([tok.bos_token_id] + ids)[o:o + args.seq])
        if len(wins) == args.n:
            break
    toks = torch.tensor(wins)
    layers = [int(x) for x in args.layers.split(",")]
    mods = {f"{l}/{t}": m for l in layers for t in TYPES
            for m in [dict(model.named_modules())[f"model.layers.{l}.{'self_attn' if t[0] in 'qkvo' else 'mlp'}.{t}"]]}
    H = {k: None for k in mods}; Xs = {k: [] for k in mods}; cnt = {k: 0 for k in mods}

    def hook(k):
        def f(m, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).double()
            H[k] = x.T @ x if H[k] is None else H[k] + x.T @ x
            cnt[k] += x.shape[0]
            Xs[k].append(inp[0].reshape(-1, inp[0].shape[-1])[:: max(1, args.n * args.seq // args.awq_tokens)].float())
        return f
    hs = [m.register_forward_hook(hook(k)) for k, m in mods.items()]
    with torch.no_grad():
        for b in range(0, len(toks), 8):
            model(toks[b:b + 8])
    for h in hs:
        h.remove()

    def find_params(x, matched):
        """Reference Quantizer.find_params (per row of x (rows, group)), 4-bit asym, min/max."""
        if matched:
            xmin, xmax = x.min(1).values, x.max(1).values
        else:
            z = torch.zeros(x.shape[0])
            xmin, xmax = torch.minimum(x.min(1).values, z), torch.maximum(x.max(1).values, z)
            both = (xmin == 0) & (xmax == 0)
            xmin[both], xmax[both] = -1, 1
        scale = (xmax - xmin) / 15
        if matched:
            scale = scale.to(torch.bfloat16).float()
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            zero = torch.clamp(torch.round(-xmin / scale), 0, 15)
        else:
            zero = torch.round(-xmin / scale)
        return scale.unsqueeze(1), zero.unsqueeze(1)

    def quantize(x, scale, zero):
        return scale * (torch.clamp(torch.round(x / scale) + zero, 0, 15) - zero)

    def gptq_ref(W, H, matched, blocksize=128, groupsize=128, percdamp=0.01):
        """fasterquant of the GPTQ reference (W: (rows, columns) = (out, in)).
        Ported from IST-DASLab/gptq (Apache-2.0), gptq.py GPTQ.fasterquant, for a parity check only."""
        W = W.clone().float(); H = H.clone().float()
        cols = W.shape[1]
        dead = torch.diag(H) == 0
        H[dead, dead] = 1; W[:, dead] = 0
        Q = torch.zeros_like(W)
        H += percdamp * torch.mean(torch.diag(H)) * torch.eye(cols)
        H = torch.linalg.cholesky(H); H = torch.cholesky_inverse(H); Hinv = torch.linalg.cholesky(H, upper=True)
        scale = zero = None
        for i1 in range(0, cols, blocksize):
            i2 = min(i1 + blocksize, cols); count = i2 - i1
            W1 = W[:, i1:i2].clone(); Q1 = torch.zeros_like(W1); Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]
            for i in range(count):
                w = W1[:, i]; dd = Hinv1[i, i]
                if (i1 + i) % groupsize == 0:
                    scale, zero = find_params(W[:, (i1 + i):(i1 + i + groupsize)], matched)
                q = quantize(w.unsqueeze(1), scale, zero).flatten()
                Q1[:, i] = q
                err1 = (w - q) / dd
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
            Q[:, i1:i2] = Q1
            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
        return Q

    def pseudo_quantize(w, matched, g=128):
        """llm-awq pseudo_quantize_tensor, zero point, group 128 (w: (out, in)).
        Ported from mit-han-lab/llm-awq (MIT), awq/quantize/quantizer.py, for a parity check only."""
        shape = w.shape; w = w.reshape(-1, g)
        mx, mn = w.amax(1, keepdim=True), w.amin(1, keepdim=True)
        s = (mx - mn).clamp(min=1e-5) / 15
        if matched:
            s = s.to(torch.bfloat16).float()
        z = (-torch.round(mn / s)).clamp(0, 15)
        return ((torch.clamp(torch.round(w / s) + z, 0, 15) - z) * s).reshape(shape)

    def awq_ref(Ws, X, matched, n_grid=20):
        x_max = X.abs().mean(0)
        ref = [X @ w.T for w in Ws]
        losses = []
        for r in range(n_grid):
            ratio = r / n_grid
            s = x_max.pow(ratio).clamp(min=1e-4)
            s = s / (s.max() * s.min()).sqrt()
            loss = sum(float(((X @ (pseudo_quantize(w * s.view(1, -1), matched) / s.view(1, -1)).T) - o)
                             .pow(2).mean()) for w, o in zip(Ws, ref))
            losses.append(loss)
        return np.array(losses)

    out = dict(layers=np.array(layers), tokens=np.array(cnt[next(iter(cnt))]))
    t0 = time.time()
    for k, m in mods.items():
        W = m.weight.detach().float()           # (out, in)
        Hk = (2.0 * H[k] / cnt[k]).float()
        out[f"W/{k}"] = W.T.numpy()              # (K, N) as q/gptq_awq.py takes it
        out[f"H/{k}"] = Hk.numpy()
        for mode, matched in (("pub", False), ("mat", True)):
            out[f"gptq_{mode}/{k}"] = gptq_ref(W, Hk, matched).T.numpy()
    for l in layers:
        for grp in GROUPS:
            ks = [f"{l}/{t}" for t in grp]
            X = torch.cat(Xs[ks[0]])
            out[f"X/{l}/{grp[0]}"] = X.numpy()
            for mode, matched in (("pub", False), ("mat", True)):
                out[f"awq_{mode}/{l}/{grp[0]}"] = awq_ref([mods[k].weight.detach().float() for k in ks], X, matched)
    np.savez(os.path.join(args.dir, "l2_ref.npz"), **out)
    meta = dict(repo=args.repo, sha=hf.HfApi().model_info(args.repo).sha, torch=torch.__version__,
                transformers=transformers.__version__, n=args.n, seq=args.seq, tokens=int(cnt[next(iter(cnt))]),
                ref_s=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(args.dir, "l2_ref_meta.json"), "w"), indent=1)
    print(json.dumps(meta))


# ---------------------------------------------------------------- cmp (JAX)
def cmp_main():
    import jax, jax.numpy as jnp
    jax.config.update("jax_default_matmul_precision", "highest")
    from q.gptq_awq import awq, gptq, rtn_kn
    fmt = "g:int4a/128/bf16"
    R = np.load(os.path.join(args.dir, "l2_ref.npz"))
    layers = [int(x) for x in R["layers"]]
    rel = lambda Q, W, H: float(np.trace((Q - W).T @ H @ (Q - W)) / np.trace(W.T @ H @ W))
    S = lambda w: np.repeat(np.asarray(rtn_kn(jnp.asarray(w), fmt, clip_search=False)[1]), 128, axis=0)
    rows = []
    for l in layers:
        for t in TYPES:
            k = f"{l}/{t}"
            W, H = R[f"W/{k}"].astype(np.float64), R[f"H/{k}"].astype(np.float64)
            ours = np.asarray(gptq(jnp.asarray(W, jnp.float32), jnp.asarray(H, jnp.float32), fmt, clip_search=False),
                              np.float64)
            rtn = np.asarray(rtn_kn(jnp.asarray(W, jnp.float32), fmt, clip_search=False)[0], np.float64)
            pub, mat = R[f"gptq_pub/{k}"].astype(np.float64), R[f"gptq_mat/{k}"].astype(np.float64)
            sc = S(W)
            same = lambda a, b: float(np.mean(np.round(a / sc) == np.round(b / sc)))
            rows.append(dict(tensor=k, K=W.shape[0], N=W.shape[1], rel_rtn=rel(rtn, W, H), rel_ours=rel(ours, W, H),
                             rel_ref_matched=rel(mat, W, H), rel_ref_published=rel(pub, W, H),
                             codes_same_matched=same(ours, mat), max_abs_diff_matched=float(np.max(np.abs(ours - mat)))))
    awqr = []
    for l in layers:
        for grp in GROUPS:
            X = R[f"X/{l}/{grp[0]}"]
            Ws = [jnp.asarray(R[f"W/{l}/{t}"], jnp.float32) for t in grp]
            Xj = jnp.asarray(X, jnp.float32)
            losses = []
            for a in range(20):
                alpha = a / 20
                act = jnp.mean(jnp.abs(Xj), axis=0)
                s = jnp.maximum(act ** alpha, 1e-4); s = s / jnp.sqrt(jnp.max(s) * jnp.min(s))
                losses.append(float(sum(jnp.mean((Xj @ (rtn_kn(W * s[:, None], fmt, clip_search=False)[0] / s[:, None])
                                                  - Xj @ W) ** 2) for W in Ws)))
            _, alpha = awq(Ws, Xj, fmt, fq=lambda w: rtn_kn(w, fmt, clip_search=False))
            ref = R[f"awq_mat/{l}/{grp[0]}"]; pub = R[f"awq_pub/{l}/{grp[0]}"]
            losses = np.array(losses)
            awqr.append(dict(group=f"{l}/{grp[0]}", alpha_ours=float(alpha), alpha_ref_matched=float(np.argmin(ref) / 20),
                             alpha_ref_published=float(np.argmin(pub) / 20),
                             loss_curve_max_rel_diff=float(np.max(np.abs(losses - ref) / np.maximum(ref, 1e-30)))))
    res = dict(format=fmt, gptq=rows, awq=awqr, jax=jax.__version__)
    json.dump(res, open(os.path.join(args.dir, "l2.json"), "w"), indent=1)
    for r in rows:
        print("{tensor:14s} K={K:5d} rtn {rel_rtn:.5f} ours {rel_ours:.5f} ref(m) {rel_ref_matched:.5f} "
              "ref(p) {rel_ref_published:.5f} same {codes_same_matched:.4f}".format(**r))
    for r in awqr:
        print(r)


ref_main() if args.mode == "ref" else cmp_main()
