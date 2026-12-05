"""WikiText-2 test windows (secondary KL text): N x T tokens, BOS + consecutive text.
  python -m q.wiki_windows OUT_DIR [N=64] [T=512]"""
import os, sys, numpy as np, pyarrow.parquet as pq, transformers, huggingface_hub as hf
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 64; T = int(sys.argv[3]) if len(sys.argv) > 3 else 512
os.makedirs(out, exist_ok=True)
tok = transformers.AutoTokenizer.from_pretrained(hf.snapshot_download("google/gemma-4-12B-it", allow_patterns=["tokenizer*", "*.json"]))
pth = hf.hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
ids = tok("".join(pq.read_table(pth).column("text").to_pylist()), add_special_tokens=False)["input_ids"]
w = np.array([[tok.bos_token_id] + ids[i * (T - 1):(i + 1) * (T - 1)] for i in range(N)], np.int32)
np.save(os.path.join(out, "windows.npy"), w); print(w.shape)
