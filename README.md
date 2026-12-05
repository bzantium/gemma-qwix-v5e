# 4-bit Gemma 4 12B on one TPU v5e: block, scale and element as design variables

Gemma 4 12B-it does not fit a 16 GB TPU v5e in bf16 (22.2 GiB of text weights). This repo
measures what the chip runs natively, then sweeps the three choices inside every 4-bit weight
format (element: int4, FP4 E2M1, NF4; block: 16 to 128; scale: bf16, FP8 E4M3, E8M0 power of
two) on the full 12B model, with scale overhead counted as effective bits. Headline: at the same
bits, FP8 E4M3 block scales match bf16 scales and beat power-of-two scales everywhere, and two
mantissa bits on the scale do most of the work; the MXFP4 vs NVFP4 gap on MMLU-Pro splits about
evenly between the scale format and the block size. The story is in
[the blog post](https://bzantium.github.io/posts/gemma4-4bit-formats/). This is Part 1 of a
series; it is research code, not a quantization library.

## Results at a glance

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/p1_frontier-dark.png"><img alt="KL to bf16 against effective bits for 41 configurations on Gemma 4 12B-it: E4M3-scaled points sit next to bf16-scaled ones and power-of-two (E8M0) points sit well above both; the frontier is NF4 with E4M3 scales, from KL 0.124 at 4.06 bits to 0.071 at 4.5; MXFP4 0.165, NVFP4-like 0.085." src="docs/figures/p1_frontier.png"></picture>

KL(bf16 || quantized) on 48 chat windows against effective bits per weight, weights only
(activations bf16), round-to-nearest with a per-block clip search, one Colab TPU v5e-1.

| E2M1 format | bits | KL | MMLU-Pro (2,500) |
|---|---:|---:|---:|
| bf16 reference | 16 | 0 | 57.9 |
| MXFP4 (block 32, E8M0, OCP rule) | 4.25 | 0.165 | 52.8 |
| block 32, E4M3 | 4.25 | 0.100 | 54.7 |
| NVFP4-like (block 16, E4M3) | 4.5 | 0.085 | 56.7 |

Every number, with the run it came from, is in [docs/results.md](docs/results.md).

## Reproduce

Needs a Colab TPU v5e-1 runtime (47 GB host RAM; the bf16 model is held on the host and streamed
to the chip one layer at a time) and about 1 h of TPU for the KL sweep plus about 2 min per
MMLU-Pro row. Files reach the runtime with `scripts/colab_put.sh` (token in `.cache/colab.env`,
from `python3 scripts/refresh_token.py '<get_runtime JSON>'`); on the runtime the repo lives in
`/content/q`.

```bash
# on the runtime, from /content/q (repo copied there; probe/ holds the setup scripts)
DL_12B=1 bash probe/bootstrap_runtime.sh            # venv (jax[tpu] 0.11.2, qwix 0.1.10, Tunix 29989b5) + checkpoint
venv/bin/python -m q.chat_windows runs/p1/kl_windows   # 64 UltraChat windows, 512 tokens, thinking off
venv/bin/python -m q.wiki_windows runs/p1/wiki_windows # secondary text (repo only)
cp results/p1/queue_all.txt runs/p1/queue.txt && echo STOP >> runs/p1/queue.txt
venv/bin/python -m q.serve --out runs/p1 --tasks kl,wiki,mmlu --queue runs/p1/queue.txt
venv/bin/python results/probe/p10_scale_cost.py runs/p10   # scale-cost timing (TPU must be free)
# back on any machine with numpy and plotkit
python scripts/analyze_p1.py results/raw/v5e-p1-2026-12-05 results/p1
python analysis/plots.py results/p1 docs/figures
```

`q.serve` loads the model once (10 to 13 min) and runs queue lines `config | tasks` in order,
skipping configs already done, so it can be restarted. Config names are `g:<element>/<block>/<scale>`
(`q/grid.py`).

## What's here

| post section | script | raw results |
|---|---|---|
| What a TPU v5e runs (dtype table, scale cost) | `results/probe/p7_v5e_dtype_matrix.py`, `results/probe/p10_scale_cost.py` | `results/raw/v5e-t0a-2026-12-05/`, `results/raw/v5e-p10-2026-12-05/` |
| The sweep, frontier, MXFP4 vs NVFP4 | `q/serve.py` (with `q/grid.py`, `q/stream.py`), `scripts/analyze_p1.py`, `analysis/plots.py` | `results/raw/v5e-p1-2026-12-05/`, `results/p1/*.tsv` |
| Reference checks (HF parity, thought block) | `results/probe/p8_hf_ref.py`, `results/probe/p9_hf_generate.py` | `results/raw/v5e-t0b-2026-12-05/` |
| Cover | `analysis/cover_ai.py` (AI-generated still life, Gemini image model; costs in `docs/figures/cover/ai/ledger.jsonl`), `analysis/cover_ai_composite.py` (dials and tiles drawn in code); earlier drawn candidates in `analysis/cover*.py` | `docs/figures/cover/` |

Parts 2 and 3 of the series are in progress in this repo (`docs/brief.md`, `docs/plan.md`).

## Known issues

See [docs/known_issues.md](docs/known_issues.md).

## Acknowledgments

Built on [JAX](https://github.com/jax-ml/jax), [Qwix](https://github.com/google/qwix) and
[Tunix](https://github.com/google/tunix) (Gemma 4 model code), on a Colab Pro TPU runtime.

## References

- [The blog post](https://bzantium.github.io/posts/gemma4-4bit-formats/)
- [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) (Gemma terms of use; not in this repo)
- [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT),
  [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (MIT),
  [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (CC BY-SA)
- [OCP MX v1.0 spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf),
  [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/),
  [QLoRA / NF4](https://arxiv.org/abs/2305.14314)

## License

MIT
