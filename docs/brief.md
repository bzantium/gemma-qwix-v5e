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
  - H3: int8 weight-only costs little quality: for 12B, KL to the layer-streamed bf16 reference
    stays below the int4 rows by a wide margin and NLL rises by less than 1% (false if NLL rises by
    1% or more); for E4B, GSM8K int8 vs bf16 shows no significant difference (McNemar, 1,319
    questions). int4 per-channel RTN costs clearly more, and a few layers carry most of that loss
    (false if the top 10% of groups by KL hold less than half of the total KL), so keeping them in
    int8 beats uniform int4 g128 at equal bytes (false if it doesn't).
  - H4: quantized 12B (int8, and int4 keep-k) scores above E4B (bf16 and int8) on GSM8K (false if
    E4B matches or beats it, McNemar). Google's QAT int4 12B is the bar the keep-k recipe is held
    to (no hypothesis on who wins).
  - H5: weight-only int8 decodes faster than bf16 for the same model (E4B) at batch 1, since decode
    is bandwidth-bound and the weight bytes read halve (false if it is not faster, e.g. because XLA
    materializes a bf16 copy of each weight first); 12B int8 reaches a stated share of the 819 GB/s
    roofline.
- **Structure:**

  | part | section | job | words |
  |---|---|---|---:|
  | opening | motive + setup | I have one 16 GB chip; the 12B weights alone are 22 GiB; what I tried | 300 |
  | baseline | bf16 doesn't fit | the OOM, the numbers for each Gemma 4 size vs 16 GB | 300 |
  | step 1 | int8 in one rule | qwix rules, loading a model bigger than HBM (quantize while loading), memory, quality, speed | 700 |
  | step 2 | int4 and what HBM really holds | int4 memory (H2), quality drop | 600 |
  | core | where int4 breaks | per-layer sensitivity, keep the few layers in int8, recovered quality | 900 |
  | result | 12B vs E4B at 16 GB | the decision table: model x precision -> memory, max context, KL, GSM8K, tokens/s; Google's QAT int4 as the bar | 600 |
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
- **Out of scope:** QAT training (Google's QAT checkpoint is used, not trained), KV cache
  quantization, GPTQ/AWQ, w8a8 (parked), MoE 26B-A4B (experts need their own rules; MoE tile 128 fails on 2112),
  31B (int4 packed ~16.3 GiB > HBM), serving stacks (vLLM TPU, MaxText), multi-chip, an agent
  loop for mixed precision (parked; the greedy keep-list is enough for the post).
- **Companion repo:** working name `gemma-qwix-v5e` (until Gate A).
- **Published:** not yet; **Announced:** not yet

## Probe results

- **P2 abstract footprint** (local CPU, `results/probe/p2_footprint.{py,log,json}`), text-only
  weights in GiB, linear layers quantized, embeddings bf16: E2B 8.66 bf16 / 6.91 int8; E4B 14.0 /
  10.31 / int4 8.46 if packed; **12B 22.18 bf16 / 12.03 int8 / int4 12.03 as JAX itemsize, 6.96 if
  packed**; 31B 57.2 / 29.9 / 16.3 packed (does not fit); 26B-A4B experts not matched by the rule
  (45.5) and `tile_size=128` fails on its 2112 dim. Changed the plan: 12B is the target; 31B and
  26B-A4B out.
- **P1b CPU sanity** (`results/probe/p1b_cpu_sanity.{py,json}`): a tiny random Gemma 4 (12B
  layout, 6 layers) through `nnx.eval_shape` + `qwix.quantize_model(PtqProvider)` +
  `quantize_params` runs; leaves come out int8 / int4 with bf16 scales; relative logit error int8
  0.018, int4 0.25, int4 g128 0.23, w8a8 0.024 (random weights, only a smoke test); an int4 leaf
  reports 1.0 byte per element (`nbytes`), as qwix issue #328 says. Whether HBM holds it packed is
  P3 on the TPU.
- **P0 install, P1 E2B on TPU, P3 int4 HBM check**: written (`results/probe/p0_install.sh`,
  `p1_quant_e2b.py`, `p3_int4_hbm.py`), not run: no v5e-1 could be created on 2026-12-05 (every
  `create_runtime` since the start returned FAILED_PRECONDITION; `list_runtimes` empty; the
  previous project recorded the Colab Pro compute units as used up on the same day).

## Gate A

- **Approved:** pending
- **Compute cap:** pending

## Framings offered at Gate A

1. **(recommended) A 22 GB model on a 16 GB chip**: 12B via qwix int8/int4 + keep-k, against E4B
   and Google's QAT int4. This brief.
2. **The int4 that doesn't shrink**: investigation of what qwix int4 actually occupies in TPU HBM
   (issue #328) and what it takes to get real packed int4. Small and sharp, but if P3 shows the TPU
   packs int4, the story is gone; it survives as one section of framing 1.
3. **A quality budget, searched by an agent**: per-layer sensitivity, then an agent loop picks a
   per-layer int4/int8 map under "KL (or score) loss under 1%". Most novel, but two topics (the
   compression and the agent), heavier compute (about 15-20 h), and the gain over a greedy keep-k
   is unproven; parked in notes.md, could follow framing 1 as its own post.
