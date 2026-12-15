"""P33: bytes a batch-1 decode step reads for Gemma 4 12B text weights, per format (no TPU).
Shapes from the h6rot run (results/raw/v5e-p2-4-2026-12-06/h6rot/h6rot.jsonl) and the HF config:
40 sliding layers (q 3840x4096, kv 3840x4096, o 4096x3840), 8 global (q 3840x8192, k 3840x512,
o 8192x3840), MLP 3840x15360 (gate, up) and 15360x3840 (down) in all 48; tied embedding 262144 x
3840 read as the lm_head each step, kept bf16 in Parts 1 and 2. KV cache reads not counted."""
import json
sl = [(3840, 4096), (3840, 4096), (4096, 3840)]; gl = [(3840, 8192), (3840, 512), (8192, 3840)]
mlp = [(3840, 15360), (3840, 15360), (15360, 3840)]
lin = sum(k * n for k, n in sl + mlp) * 40 + sum(k * n for k, n in gl + mlp) * 8
emb = 262144 * 3840
fmt = {"bf16": 2, "int8 per channel": 1, "int4 per channel": 0.5,
       "int4 g128 asym (bf16 s, 4-bit z)": 0.5 + 2.5 / 128, "int4 g32 sym E4M3": 0.5 + 1 / 32,
       "NVFP4-like (E2M1, g16, E4M3)": 0.5 + 1 / 16}
out = {"linear_params": lin, "embedding_params": emb, "rows": {}}
for name, b in fmt.items():
    lb = lin * b; tot = lb + emb * 2
    out["rows"][name] = dict(linear_GiB=lb / 2**30, total_GiB=tot / 2**30, lm_head_share=emb * 2 / tot,
                             ms_at_642GBs=tot / 642e6, tok_s_at_642GBs=642e9 / tot)
print(json.dumps(out, indent=1)); json.dump(out, open("results/probe/p33_bytes_model.json", "w"), indent=1)
