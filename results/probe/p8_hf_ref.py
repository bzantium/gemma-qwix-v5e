"""Independent reference: HF transformers (torch CPU, bf16) NLL on the first kl windows, to check the Tunix forward."""
import json, sys, time, numpy as np, torch, transformers, huggingface_hub as hf
import os
win = np.load(sys.argv[1])[: int(sys.argv[2])]
af = os.path.join(os.path.dirname(sys.argv[1]), "amask.npy")
am = np.load(af)[: len(win)] if os.path.exists(af) else None
T = int(sys.argv[3]) if len(sys.argv) > 3 else win.shape[1]
d = hf.snapshot_download("google/gemma-4-12B-it", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
t0 = time.time()
cls = getattr(transformers, "AutoModelForImageTextToText", None)
try:
    m = transformers.AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16)
except Exception as e:
    print("causal LM load failed:", e, flush=True)
    m = cls.from_pretrained(d, torch_dtype=torch.bfloat16)
m.eval(); print("loaded", type(m).__name__, round(time.time() - t0), "s", flush=True)
out = []
with torch.no_grad():
    for wi, w in enumerate(win):
        x = torch.tensor(w[:T])[None]
        lg = m(input_ids=x).logits[0, :-1].float()
        lp = torch.log_softmax(lg, -1)
        nll = -lp.gather(-1, x[0, 1:, None])[:, 0]
        row = dict(nll=float(nll.mean()), top1=lg.argmax(-1)[:16].tolist())
        if am is not None:
            mk = torch.tensor(am[wi][: T - 1])
            row["nll_masked"] = float((nll * mk).sum() / mk.sum())
        out.append(row)
        print(out[-1]["nll"], out[-1].get("nll_masked"), flush=True)
json.dump(dict(T=T, rows=out, transformers=transformers.__version__, torch=torch.__version__), open(sys.argv[4] if len(sys.argv) > 4 else "p8_hf_ref.json", "w"), indent=1)
print("done")
