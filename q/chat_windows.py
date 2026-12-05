"""Build KL windows from UltraChat-200k test_sft (MIT) in the Gemma 4 chat format, thinking off.

Each window is one conversation rendered with the chat template, truncated to T tokens and padded
with pad id; amask[b, t] = 1 where token t+1 (the next-token target) is inside an assistant reply.
  python -m q.chat_windows OUT_DIR [N=64] [T=512]
"""
import json, os, sys
import numpy as np, pyarrow.parquet as pq, transformers, huggingface_hub as hf

out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 64; T = int(sys.argv[3]) if len(sys.argv) > 3 else 512
os.makedirs(out, exist_ok=True)
d = hf.snapshot_download("google/gemma-4-12B-it", allow_patterns=["tokenizer*", "*.json", "chat_template*"])
tok = transformers.AutoTokenizer.from_pretrained(d)
p = hf.hf_hub_download("HuggingFaceH4/ultrachat_200k", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet", repo_type="dataset")
MODEL_OPEN, EMPTY_THOUGHT = "<|turn>model\n", "<|channel>thought\n<channel|>"
gp = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
assert gp.endswith(MODEL_OPEN + EMPTY_THOUGHT), repr(gp[-60:])
rows = pq.read_table(p, columns=["prompt_id", "messages"]).to_pylist()
rng = np.random.default_rng(20261205)
order = rng.permutation(len(rows))
win, am, ids_used = [], [], []
for i in order:
    msgs = [{"role": m["role"], "content": m["content"]} for m in rows[i]["messages"]]
    if not msgs or msgs[0]["role"] != "user":
        continue
    text = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    # With thinking off the model writes an empty thought block at the start of every reply (it is
    # in the generation prompt), but the template drops it from history turns; put it back so the
    # replies are scored in the form the model itself produces.
    text = text.replace(MODEL_OPEN, MODEL_OPEN + EMPTY_THOUGHT)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if len(ids) < T // 2:
        continue
    spans, pos = [], 0
    for m in msgs:
        k = text.find(m["content"], pos)
        assert k >= 0
        if m["role"] == "assistant":
            spans.append((k, k + len(m["content"])))
        pos = k + len(m["content"])
    inside = np.array([any(a <= s and e <= b for a, b in spans) for s, e in offs], dtype=bool)
    ids = ids[:T]; inside = inside[:T]
    if inside[1:].sum() < T // 4:  # need enough assistant targets inside the window
        continue
    pad = T - len(ids)
    ids = ids + [tok.pad_token_id] * pad
    inside = np.concatenate([inside, np.zeros(pad, bool)])
    win.append(ids); am.append(inside[1:]); ids_used.append(rows[i]["prompt_id"])
    if len(win) == N:
        break
win = np.array(win, np.int32); am = np.array(am, np.float32)
assert (win[:, 0] == tok.bos_token_id).all(), win[:, :3]
np.save(os.path.join(out, "windows.npy"), win); np.save(os.path.join(out, "amask.npy"), am)
json.dump(dict(source="HuggingFaceH4/ultrachat_200k test_sft", seed=20261205, prompt_ids=ids_used, T=T,
               assistant_tokens_per_window=am.sum(1).tolist()), open(os.path.join(out, "windows_meta.json"), "w"), indent=1)
print(win.shape, "assistant targets per window: mean", am.sum(1).mean(), "min", am.sum(1).min())
print(repr(tok.decode(win[0][:80])))
