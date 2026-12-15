# 4-bit Gemma 4 12B on one TPU v5e: block, scale and element as design variables

Gemma 4 12B-it does not fit a 16 GB TPU v5e in bf16 (22.2 GiB of text weights). This repo
measures what the chip runs natively, then sweeps the three choices inside every 4-bit weight
format (element: int4, FP4 E2M1, NF4; block: 16 to 128; scale: bf16, FP8 E4M3, E8M0 power of
two) on the full 12B model, with scale overhead counted as effective bits. Headline: at the same
bits, FP8 E4M3 block scales match bf16 scales and beat power-of-two scales everywhere, and two
mantissa bits on the scale do most of the work; the MXFP4 vs NVFP4 gap on MMLU-Pro splits about
evenly between the scale format and the block size. The story is in
[the blog post](https://bzantium.github.io/posts/gemma4-4bit-formats/). This is Part 1 of a
series; Part 2 (where the 4-bit loss sits on this model, why, and which fix wins it back) is in the
same repo, see [Part 2](#part-2-outliers-gptq-and-rotation), and so is Part 3 (decode speed and
memory of Part 2's recipe through XLA and a Pallas kernel), see [Part 3](#part-3-a-4-bit-decode-kernel).
It is research code, not a quantization library.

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
# on the runtime, from /content/q (repo copied there); the setup scripts expect to sit in probe/
mkdir -p probe && cp scripts/{bootstrap_runtime,hostguard,hostmon}.sh results/probe/p0_install.sh probe/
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

### Part 2: outliers, GPTQ and rotation

Post: [A Few Loud Channels: Why Rotation Alone Isn't Enough for 4-bit Gemma 4](https://bzantium.github.io/posts/gemma4-4bit-outliers-rotation/).
Headline: a block Hadamard rotation plus GPTQ keeps the model closest to bf16 (lowest KL) at the
format's own bits in both coarse formats, while rotation alone barely helps int4 group 128 and
hurts MXFP4; on MMLU-Pro the 4-bit fixes are within noise of each other.

| int4 group 128 asym (4.156 bits) | KL | MMLU-Pro |
|---|---:|---:|
| RTN | 0.181 | 51.92 |
| GPTQ | 0.087 | 55.16 |
| AWQ | 0.098 | 56.72 |
| GPTQ + Hadamard | 0.046 | 56.40 |

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/p2_rotation-dark.png"><img alt="Per tensor, GPTQ's local error divided by GPTQ + Hadamard's against the input's largest-to-median channel ratio: the gain grows with the outlier strength." src="docs/figures/p2_rotation.png"></picture>

Same runtime and checkpoint as Part 1. Part 2 adds C4 calibration windows and runs two queues on
one `q.serve` process each: `scripts/p2_1_queue_run2.txt` (RTN rows, bf16-restore rows, keep-k
rows, exact outlier rows, RTN + Hadamard picks, the per-tensor cause statistics; raw files in
`results/raw/v5e-p2-1-2026-12-06/`) and `scripts/p2_1_queue.txt` (GPTQ, AWQ and their stacks with
exact rows and Hadamard, per-tensor rotation statistics, Block-AP; raw files in
`results/raw/v5e-p2-4-2026-12-06/`). Google's QAT checkpoint runs as a third server with its own
weights (`results/raw/v5e-p2-1-qat-2026-12-06/`). Every GPTQ/AWQ row takes 15 to 35 min to build
plus about 4 min of eval.

```bash
# on the runtime, from /content/q
venv/bin/python -m q.c4_windows runs/c4_calib              # 128 C4 windows x 2,048 tokens
for Q in p2_1_queue_run2 p2_1_queue; do                     # each queue ends with STOP
  mkdir -p runs/$Q && cp scripts/$Q.txt runs/$Q/queue.txt
  venv/bin/python -m q.serve --out runs/$Q --tasks kl,mmlu --mmlu data/mmlu_pro_2500.json \
    --calib runs/c4_calib/windows.npy --queue runs/$Q/queue.txt
done
# QAT checkpoint: KL against the base model's reference (copied in), then MMLU-Pro
mkdir -p runs/qat/kl && cp -r runs/p2_1_queue/kl_windows runs/qat/ && rm -f runs/qat/kl_windows/RELOAD
cp runs/p2_1_queue/kl/ref.npz runs/p2_1_queue/kl/ref.json runs/qat/kl/
cp scripts/p2_1_qat_kl_queue.txt runs/qat/queue.txt
venv/bin/python -m q.serve --out runs/qat --tasks kl --repo google/gemma-4-12B-it-qat-q4_0-unquantized \
  --queue runs/qat/queue.txt
cp scripts/p2_1_qat_mmlu_queue.txt runs/qat/queue.txt
venv/bin/python -m q.serve --out runs/qat --tasks mmlu --mmlu data/mmlu_pro_2500.json \
  --repo google/gemma-4-12B-it-qat-q4_0-unquantized --queue runs/qat/queue.txt
# back on any machine with numpy and plotkit
python scripts/analyze_p2_1.py results/raw/v5e-p2-4-2026-12-06 results/p2
python scripts/analyze_p2_1_qat.py results/raw/v5e-p2-1-qat-2026-12-06 results/raw/v5e-p2-4-2026-12-06 results/p2
python scripts/analyze_p2_2.py results/raw/v5e-p2-1-2026-12-06 results/p2 results/raw/v5e-p2-4-2026-12-06
python scripts/analyze_p2_4.py results/p2 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06
python scripts/analyze_p2_h6rot.py results/raw/v5e-p2-4-2026-12-06/h6rot/h6rot.jsonl results/p2
python scripts/analyze_p2_5.py results/raw/v5e-p2-4-2026-12-06 results/p2
python scripts/analyze_p2_8.py results/p2 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06
python scripts/analyze_p2_extra.py results/p2 results/raw/v5e-p1-2026-12-05 results/raw/v5e-p2-4-2026-12-06 results/raw/v5e-p2-1-qat-2026-12-06
python analysis/plots_p2.py results/p2 results/raw/v5e-p2-4-2026-12-06/h6rot/h6rot.jsonl docs/figures
```

Queue lines are `ptq:<method>:<config> | tasks` (`q/ptq.py`: methods `rtn`, `gptq`, `awq`, with
`+orow<f>`, `+had` and `+bap`), `h6rot:<layers>@<configs>` and `bapdiag:<n>@<method>:<config>`
(`q/serve_core.py`). Which run produced which file is in [docs/results.md](docs/results.md#results-part-2).

### Part 3: a 4-bit decode kernel

Same runtime and checkpoint. Part 3 times token-by-token decode of the whole 12B text model held
in HBM (`q/decode.py`, Tunix's Gemma 4 with its sliding-window KV cache), every linear layer in one
format: int8 and int4 per channel through XLA, Part 2's int4 group 128 asym through XLA, and the
same format through the Pallas kernel in `q/w4kernel.py` (`w4mm`), with and without Part 2's online
rotation. Speed runs use RTN codes of the real weights; P3-0 (per-channel KL) reuses Part 2's
harness. One host load of the bf16 model takes 10 to 13 min. The story is in
[the Part 3 post](https://bzantium.github.io/posts/gemma4-int4-decode-kernel/).

Headline: through XLA, Part 2's int4 group 128 format decodes slower than int8 per channel (35.54 vs
20.66 ms per token at batch 1, 0.58x); through the kernel it takes 12.31 ms, 1.68x int8, the ratio
of the bytes each step reads (1.47x at batch 8). The online rotation costs 1.1% at batch 1, and at
8k context the kernel fits 16 sequences against int8's 8 (494 vs 258 tokens/s).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/p3_decode-dark.png"><img alt="Decode time per token at batch 1 for Gemma 4 12B on one TPU v5e: int4 group 128 through XLA 35.54 ms (0.58x int8), int8 per channel 20.66 ms, int4 group 128 through the Pallas kernel 12.31 ms (1.68x int8, about the ratio of the bytes each reads), and 12.45 ms with Part 2's online rotation." src="docs/figures/p3_decode.png"></picture>

| format | batch 1, ms/token | batch 8, ms/token | HBM after load, GiB |
|---|---:|---:|---:|
| int8 per channel, XLA | 20.66 | 24.60 | 12.04 |
| int4 group 128, XLA | 35.54 | 35.21 | 7.29 |
| int4 group 128, Pallas kernel | 12.31 | 16.75 | 7.21 |
| same + online rotation | 12.45 | 16.69 | 7.22 |

```bash
# on the runtime, from /content/q
mkdir -p runs/p3_0 && cp scripts/p3_0_queue.txt runs/p3_0/p3_0_queue.txt          # per-channel RTN and GPTQ + Hadamard, KL
venv/bin/python -m q.serve --out runs/p3_0 --tasks kl --calib runs/c4_calib/windows.npy --queue runs/p3_0/p3_0_queue.txt
venv/bin/python results/probe/p3_1_decode.py runs/p3_1 int8pc,int4pc,g128x,k128,k128+had,kpc,k32,int8pc!mb,k128!mb
venv/bin/python results/probe/p3_4_6.py runs/p3_4_6 runs/p1/kl_windows   # rotation pairs, 8k batch 8, kernel = XLA
venv/bin/python results/probe/p32_tpu_shapes.py runs/p32                 # first cut and XLA paths per shape (saved as p32_v2.jsonl)
python3 scripts/p3_2_commands.py results/probe/p3_2/p3_2.jsonl > runs/p3_2_run.sh && bash runs/p3_2_run.sh   # kernel steps
bash results/probe/p3_5/p3_5_run.sh                                       # per-shape table, scan harness
venv/bin/python results/probe/p3_7_unrolled.py runs/p3_7                 # scan vs unrolled harness
# back on any machine with numpy and plotkit
python scripts/analyze_p3_0.py results/p3 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06 results/raw/v5e-p3-0-2026-12-06
python scripts/analyze_p3_1.py results/p3 results/raw/v5e-p3-1-2026-12-06/p3_1.jsonl results/raw/v5e-p3-4-6-2026-12-06/p3_4_6.jsonl
python results/probe/p32_summary.py results/probe/p32/p32_v2.jsonl
python results/probe/p3_2_summary.py results/probe/p3_2/p3_2.jsonl
python results/probe/p3_5_summary.py results/probe/p3_5/p3_5.jsonl
python results/probe/p3_7_summary.py results/probe/p3_7/p3_7.jsonl
python analysis/plots_p3.py results/p3 docs/figures
python analysis/cover_p3.py docs/figures/cover
```

Kinds in `p3_1_decode.py` (`q/decode.py`): `int8pc`, `int4pc`, `g128x` (XLA's fastest path per
shape on the per-matmul benchmark), `k128` / `kpc` / `k32` (the kernel at group 128 asym, per
channel, group 32 sym), `+had` for the online rotation, `!mb` for the largest batch at 8k context.
The kernel's CPU tests (Pallas interpret mode, about 30 s; they skip without Tunix, so check that
they ran):

```bash
JAX_PLATFORMS=cpu uv run --no-project -p 3.12 --with jax==0.11.2 --with flax --with qwix==0.1.10 \
  --with jaxtyping --with huggingface_hub --with pytest \
  --with "google-tunix @ git+https://github.com/google/tunix@29989b59f9cfa77b4108dbd7cf6af189b56e07fe" pytest tests/test_decode_tiny.py
```

`results/probe/p31_kernel_cpu.py` and `p34_kernel2_cpu.py` are the earlier CPU checks of the first
cut and of `w4mm` against a float reference. In `results/probe/p32/`, `p32_v2.jsonl` is the run the
results use; `p32.jsonl`, `p32_n3840.jsonl` and `p32_try1.jsonl` are the superseded first version
(unpadded XLA at batch 1, one activation reused) and a failed first try.
Which run produced which file is in [docs/results.md](docs/results.md#results-part-3).

## What's here

| post section | script | raw results |
|---|---|---|
| What a TPU v5e runs (dtype table, scale cost) | `results/probe/p7_v5e_dtype_matrix.py`, `results/probe/p10_scale_cost.py` | `results/raw/v5e-t0a-2026-12-05/`, `results/raw/v5e-p10-2026-12-05/` |
| The sweep, frontier, MXFP4 vs NVFP4 | `q/serve.py` (with `q/grid.py`, `q/stream.py`), `scripts/analyze_p1.py`, `analysis/plots.py` | `results/raw/v5e-p1-2026-12-05/`, `results/p1/*.tsv` |
| Reference checks (HF parity, thought block) | `results/probe/p8_hf_ref.py`, `results/probe/p9_hf_generate.py` | `results/raw/v5e-t0b-2026-12-05/` |
| Part 2: baselines, where and why, fixes, stacks (`p2_1`, `p2_2`, `p2_4`) | `q/ptq.py`, `q/gptq_awq.py`, `q/calib.py`, `scripts/analyze_p2_1.py`, `_p2_1_qat.py`, `_p2_2.py`, `_p2_4.py`, `_p2_8.py`, `_p2_extra.py` | `results/raw/v5e-p2-1-2026-12-06/`, `results/raw/v5e-p2-1-qat-2026-12-06/`, `results/raw/v5e-p2-4-2026-12-06/`, `results/p2/*.tsv` |
| Part 2: why the rotation works best with GPTQ (per tensor) | `q/h6rot.py`, `scripts/analyze_p2_h6rot.py` | `results/raw/v5e-p2-4-2026-12-06/h6rot/` |
| Part 2, what else was tried (not in the post): Block-AP on top, which raised KL at both learning rates (results P2-5) | `q/blockap.py`, `scripts/analyze_p2_5.py`, `tests/test_blockap_consistency.py` | `results/raw/v5e-p2-4-2026-12-06/{kl,mmlu,bapdiag}/` |
| Part 2: figures and cover | `analysis/plots_p2.py`; cover `analysis/cover_ai_p2.py` (Gemini image plates, costs in `docs/figures/cover/ai/ledger-p2.jsonl`), `analysis/cover_ai_p2_composite.py` (meters and fill drawn in code) | `docs/figures/` |
| Cover | `analysis/cover_ai.py` (AI-generated still life, Gemini image model; costs in `docs/figures/cover/ai/ledger.jsonl`), `analysis/cover_ai_composite.py` (dials and tiles drawn in code); earlier drawn candidates in `analysis/cover*.py` | `docs/figures/cover/` |
| Part 3: decode speed and memory per format, the rotation's cost, largest batch at 8k | `q/decode.py`, `q/w4kernel.py`, `results/probe/p3_1_decode.py`, `results/probe/p3_4_6.py`, `scripts/analyze_p3_1.py` | `results/raw/v5e-p3-1-2026-12-06/`, `results/raw/v5e-p3-4-6-2026-12-06/`, `results/p3/*.tsv` |
| Part 3: kernel steps and the per-matmul benchmark (scan vs unrolled) | `results/probe/p3_2_kernel.py`, `results/probe/p3_7_unrolled.py`, `results/probe/p3_{2,5,7}_summary.py` | `results/probe/p3_2/`, `results/probe/p3_5/`, `results/probe/p3_7/` |
| Part 3: were the blocks worth it (per-channel KL) | `scripts/p3_0_queue.txt`, `scripts/analyze_p3_0.py` | `results/raw/v5e-p3-0-2026-12-06/`, `results/p3/p3_0.tsv` |
| Part 3: figures and cover sketches | `analysis/plots_p3.py`, `analysis/cover_p3.py` | `docs/figures/p3_*`, `docs/figures/cover/cover-{conveyor,bits,layers}.png`, `sheet-p3.png` |
| Tests | `tests/` (CPU: `pytest -q`; the JAX tests need jax CPU and tunix and skip without them; `test_p2_tsv_fresh.py` needs only numpy) | |
| Session glue (not needed to reproduce) | `scripts/session/` | |


## Known issues

See [docs/known_issues.md](docs/known_issues.md).

## Acknowledgments

Built on [JAX](https://github.com/jax-ml/jax), [Qwix](https://github.com/google/qwix) and
[Tunix](https://github.com/google/tunix) (Gemma 4 model code), on a Colab Pro TPU runtime.

## References

- [The blog post](https://bzantium.github.io/posts/gemma4-4bit-formats/) (Part 1), [Part 2](https://bzantium.github.io/posts/gemma4-4bit-outliers-rotation/), [Part 3](https://bzantium.github.io/posts/gemma4-int4-decode-kernel/)
- [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) (Gemma terms of use; not in this repo)
- [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT),
  [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (MIT),
  [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (CC BY-SA)
- Part 2: [C4](https://huggingface.co/datasets/allenai/c4) (ODC-BY; calibration windows),
  [google/gemma-4-12B-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized)
  (Gemma terms; not in this repo), [unsloth/gemma-3-270m-it](https://huggingface.co/unsloth/gemma-3-270m-it)
  (Gemma terms; parity check only)
- [GPTQ](https://arxiv.org/abs/2210.17323) and its reference code
  [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) (Apache-2.0), [AWQ](https://arxiv.org/abs/2306.00978)
  and [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq) (MIT): `q/p2_7.py` ports their
  quantizers for a parity check; [QuIP](https://arxiv.org/abs/2307.13304),
  [QuaRot](https://arxiv.org/abs/2404.00456), [MR-GPTQ](https://arxiv.org/abs/2509.23202)
- [OCP MX v1.0 spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf),
  [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/),
  [QLoRA / NF4](https://arxiv.org/abs/2305.14314)

## License

MIT
