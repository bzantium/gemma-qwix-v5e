"""End-to-end vLLM TPU run: greedy outputs and decode tok/s.

usage: e2e.py OUT.json
"""
import json
import os
import sys
import time

from vllm import LLM, SamplingParams

MODEL = os.environ.get("E2E_MODEL", "RedHatAI/Qwen3-4B-quantized.w4a16")
PROMPTS = [
    "The capital of France is",
    "Write a haiku about the ocean.",
    "Explain what a hash table is in two sentences.",
    "List three prime numbers greater than 100:",
    "Translate 'good morning' into Spanish, French and German.",
    "def fibonacci(n):",
    "The theory of relativity states that",
    "Q: What is 17 * 23?\nA:",
]


def main():
    llm = LLM(model=MODEL,
              max_model_len=1024,
              max_num_seqs=8,
              max_num_batched_tokens=512,
              gpu_memory_utilization=0.85,
              seed=0)
    greedy = SamplingParams(temperature=0.0, max_tokens=64, logprobs=1)
    t0 = time.perf_counter()
    outs = llm.generate(PROMPTS, greedy)
    first = time.perf_counter() - t0
    results = []
    for o in outs:
        c = o.outputs[0]
        lp = [next(iter(d.values())).logprob for d in (c.logprobs or [])]
        results.append({
            "prompt": o.prompt,
            "text": c.text,
            "token_ids": list(c.token_ids),
            "logprobs": lp
        })
    speed = {}
    for bs in (1, 8):
        sp = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
        llm.generate(PROMPTS[:bs], sp)  # warm up / compile this batch size
        t = time.perf_counter()
        o = llm.generate(PROMPTS[:bs], sp)
        dt = time.perf_counter() - t
        n = sum(len(x.outputs[0].token_ids) for x in o)
        speed[f"bs{bs}"] = {"tokens": n, "seconds": dt, "tok_s": n / dt}
        print("speed", bs, speed[f"bs{bs}"], flush=True)
    json.dump(
        {
            "model": MODEL,
            "env": {
                k: os.environ.get(k)
                for k in ("ENABLE_WNA16_MATMUL_KERNEL", "PYTHONPATH")
            },
            "first_generate_s": first,
            "results": results,
            "speed": speed
        },
        open(sys.argv[1], "w"),
        indent=1)
    for r in results:
        print(repr(r["text"][:120]))


if __name__ == "__main__":
    main()
