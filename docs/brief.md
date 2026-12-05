# Brief

- **Topic:** fitting a Gemma 4 model that does not fit in bf16 onto one 16 GB TPU v5e chip with
  Google's JAX quantization library (qwix PTQ), and what it costs in quality and speed.
- **Environment:** Colab Pro, TPU v5e-1 (15.75 GiB HBM, 47 GB host RAM, 819 GB/s, 197 TFLOPs bf16,
  393 TOPS int8) through the Colab MCP tools; local WSL PC (RTX 3060 Ti 8 GB) only for CPU work
  (abstract shapes, analysis, figures). Stack: jax 0.11.x, flax 0.12.x, qwix 0.1.10 (PyPI,
  2026-11-13), Tunix main at 29989b5 (Gemma 4 NNX model + safetensors loader).
- **Reader:** an ML engineer who runs JAX or PyTorch models and knows what int8/int4 means, has
  one accelerator (a Colab TPU, a 16 GB GPU) and wants a bigger model on it; has not used qwix.
- **Promise:** on one 16 GB v5e, qwix weight-only quantization lets you run Gemma 4 12B, whose
  bf16 weights (22 GiB) can't fit; the post shows what each step (int8, int4, which layers to
  keep) buys in memory and costs in quality and decode speed, and whether that 12B beats the
  largest model that fits unquantized.
- **Main question:** with 16 GB to spend, is a quantized bigger model better than an unquantized
  smaller one, and how far down (int8, int4) can it go before it stops being worth it?
- **Prior work:**
  - qwix README and docs (https://github.com/google/qwix, https://qwix.readthedocs.io): PTQ, QAT,
    weight-only and w8a8, int8/int4/fp8, regex rules; no Gemma PTQ example, no numbers.
  - qwix issue #328 (https://github.com/google/qwix/issues/328, open): an int4 QArray reports
    1.0 byte per element, the same as int8 (measured with `nbytes`, not HBM).
  - AQT (https://github.com/google/aqt): end-of-life, replaced by qwix. AQT v5e blog: int8 up to
    2x (https://cloud.google.com/blog/products/compute/accurate-quantized-training-aqt-for-tpu-v5e).
  - Gemma 3 QAT blog (https://developers.googleblog.com/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/):
    27B from 54 GB to 14.1 GB, GPU; Gemma 4 has `-qat-q4_0-unquantized` bf16 checkpoints for
    E2B, E4B, 12B, 26B-A4B, 31B.
  - dev.to, raw JAX Gemma 4 E2B W4A16 on v6e (https://dev.to/gde/one-tpu-chip-eight-agents-serving-small-agent-workloads-with-raw-jax-2cc4):
    hand-written, no qwix.
  - MaxText (`use_qwix_quantization`) and vLLM TPU (qwix rules, fp8 benchmarks for Gemma 4
    31B/26B; int8 W8A8 and int4 W4A16 on v5 marked "Untested").
- **What this post adds:** the first end-to-end qwix PTQ run of a Gemma model on a TPU with
  memory, quality and speed measured together, on hardware a reader can rent; what int4 really
  occupies in HBM; which layers break at int4; quantized 12B vs bf16 E4B at the same budget.
- **Probe results:** see "Probe results" below (filled from `results/probe/`).
- **Narrative style:** optimization journey (fitting the model step by step: bf16 OOM -> int8 ->
  int4 -> keep the sensitive layers) with one investigation section at its core (where int4
  quality goes, layer by layer). It fits because the material is a baseline that fails and a
  sequence of changes, each with a cost and a gain; the reader wants the recipe and which step
  mattered.
- **Hypotheses:**
  - H1: Gemma 4 12B in int8 weight-only fits in 15.75 GiB with room for a useful KV cache (false
    if the model plus a 4k-token batch-1 cache OOMs).
  - H2: int4 weight-only through qwix occupies about half of int8 in v5e HBM (false if
    `memory_stats` shows int4 weights at the int8 size, as #328 reports for `nbytes`).
  - H3: int8 weight-only costs little quality (false if WikiText NLL rises by more than 1% or the
    task score drops by more than 1 point vs a bf16 reference); int4 per-channel RTN costs
    clearly more, and a few layers carry most of that loss (false if the loss is spread evenly).
  - H4: quantized 12B (int8, and int4 with sensitive layers kept) scores above bf16 E4B on the
    same eval (false if E4B bf16 matches or beats it).
  - H5: weight-only int8 decodes faster than bf16 for the same model at batch 1, since decode is
    bandwidth-bound and the weights read halve (false if decode is not faster, e.g. because XLA
    dequantizes to bf16 in HBM first).
- **Structure:**

  | part | section | job | words |
  |---|---|---|---:|
  | opening | motive + setup | I have one 16 GB chip; the 12B weights alone are 22 GiB; what I tried | 300 |
  | baseline | bf16 doesn't fit | the OOM, the numbers for each Gemma 4 size vs 16 GB | 300 |
  | step 1 | int8 in one rule | qwix rules, loading a model bigger than HBM (quantize while loading), memory, quality, speed | 700 |
  | step 2 | int4 and what HBM really holds | int4 memory (H2), quality drop | 600 |
  | core | where int4 breaks | per-layer sensitivity, keep the few layers in int8, recovered quality | 900 |
  | result | 12B vs E4B at 16 GB | the decision table: model x precision -> memory, score, tokens/s | 500 |
  | ending | lessons + how it was measured | 3 imperatives; link to repo verification | 300 |

- **One post or a series:** one post.
- **Title candidates:**
  1. A 22 GB Model on a 16 GB TPU: Quantizing Gemma 4 with Qwix
  2. Is a Quantized 12B Better Than a bf16 4B on One Chip?
  3. Where int4 Breaks: Fitting Gemma 4 12B on a TPU v5e
- **Cover idea:** something too big being folded to fit a small box (a large block folding in
  halves into a chip outline), with one fold left unfolded (the sensitive layers); message line
  "it fits once you know what not to squeeze". No numbers on the cover; palette differs from the
  last two covers.
- **Out of scope:** QAT (training), KV cache quantization (one repo check at most), GPTQ/AWQ (one
  repo check at most), MoE 26B-A4B (experts need their own rules; MoE tile 128 fails on 2112),
  31B (int4 packed ~16.3 GiB > HBM), serving stacks (vLLM TPU, MaxText), multi-chip, an agent
  loop for mixed precision (parked; the greedy keep-list is enough for the post).
- **Companion repo:** working name `gemma-qwix-v5e` (until Gate A).
- **Published:** not yet; **Announced:** not yet

## Probe results

(filled below)

## Gate A

- **Approved:** pending
- **Compute cap:** pending
