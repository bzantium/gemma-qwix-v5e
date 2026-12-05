"""Sanity: greedy chat reply from gemma-4-12B-it in HF transformers (torch CPU), plus next-token
top-5 on a plain sentence, to tell a broken forward from an off-distribution metric."""
import time, torch, transformers, huggingface_hub as hf
d = hf.snapshot_download("google/gemma-4-12B-it", allow_patterns=["*.json", "*.safetensors", "tokenizer*", "chat_template*"])
tok = transformers.AutoTokenizer.from_pretrained(d)
m = transformers.AutoModelForImageTextToText.from_pretrained(d, dtype=torch.bfloat16).eval()
print(type(m).__name__, m.config.text_config._attn_implementation if hasattr(m.config, "text_config") else "", flush=True)
msgs = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False, return_dict=True)
t0 = time.time()
with torch.no_grad():
    out = m.generate(**ids, max_new_tokens=24, do_sample=False)
print("GEN:", repr(tok.decode(out[0, ids["input_ids"].shape[1]:])), round(time.time() - t0), "s", flush=True)
for s in ["The capital of France is", "Robert Boulter is an English film, television and theatre"]:
    x = tok(s, return_tensors="pt")
    with torch.no_grad():
        lg = m(**x).logits[0, -1].float()
    top = torch.topk(torch.log_softmax(lg, -1), 5)
    print(repr(s), "->", [(tok.decode([int(i)]), round(float(v), 2)) for v, i in zip(top.values, top.indices)], "bos", int(x["input_ids"][0, 0]), flush=True)
