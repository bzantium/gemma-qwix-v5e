"""C4 calibration windows for Part 2 (GPTQ / AWQ calibration; training text comes from a different
shard). allenai/c4, en, one validation shard; documents shuffled with a fixed seed; each document
with at least --seq tokens (BOS added) gives one window at a random offset, as in the GPTQ
reference. Disjoint from the eval text (UltraChat windows, MMLU-Pro).

  python -m q.c4_windows OUT_DIR [--n 128] [--seq 2048] [--shard en/c4-validation.00000-of-00008.json.gz]
writes OUT_DIR/windows.npy (int32 [n, seq]) and OUT_DIR/windows_meta.json.
"""
import argparse, gzip, json, os
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--shard", default="en/c4-validation.00000-of-00008.json.gz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tokenizer", default="google/gemma-4-12B-it")
    a = p.parse_args()
    import huggingface_hub as hf, transformers
    f = hf.hf_hub_download("allenai/c4", a.shard, repo_type="dataset")
    tok = transformers.AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in gzip.open(f, "rt")]
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(docs))
    wins, used = [], []
    for i in order:
        ids = tok(docs[i], add_special_tokens=False)["input_ids"]
        ids = [tok.bos_token_id] + ids
        if len(ids) < a.seq:
            continue
        o = int(rng.integers(0, len(ids) - a.seq + 1))
        wins.append(ids[o: o + a.seq]); used.append(int(i))
        if len(wins) == a.n:
            break
    assert len(wins) == a.n, len(wins)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "windows.npy"), np.asarray(wins, np.int32))
    json.dump(dict(shard=a.shard, n=a.n, seq=a.seq, seed=a.seed, docs_in_shard=len(docs), doc_indices=used,
                   tokenizer=a.tokenizer), open(os.path.join(a.out, "windows_meta.json"), "w"))
    print("wrote", a.n, "windows of", a.seq, "from", len(docs), "docs")


if __name__ == "__main__":
    main()
