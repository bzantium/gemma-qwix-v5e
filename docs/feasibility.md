# Feasibility (series)

Zero-unit checks only: docs, source reading, tiny local runs under `scripts/capped.sh`, existing
data. Input to each part's Gate A, not a commitment (brief.md, Series arc, working rule). Verdicts:
**go** (checked, no blocker), **risk** (plausible, one named thing could break it), **blocker**
(as designed, it cannot be done).

## Part 1: formats (done)

Published as PR #83 (not merged). Every number traces to `docs/results.md`.

## Part 2: where the points go, and a targeted fix

| assumption | checked how | verdict |
|---|---|---|
| GPTQ and AWQ run per layer in the streamed harness, on every Part 1 format including MXFP4 | `q/gptq_awq.py`, `tests/test_gptq_awq.py` (identity Hessian = RTN on 4 formats; beats RTN; matches qwix gptq_core within 15%); `q/calib.py`, `tests/test_calib_tiny.py` (captured inputs exact; 6-layer sequential GPTQ 2.84 vs RTN 3.62 final-hidden MSE) | go |
| qwix GPTQ is usable as an outside check on bf16 weights | bug reproduced on upstream main, fixed on fork PR bzantium/qwix#1 (review addressed) | go (fork) |
| one GPTQ layer of the 12B (down_proj Hessian 15360^2 fp32, 0.94 GB) and the Hessian capture fit the time estimate | P2-0 on runtime gqv5e-p2a3, running now | pending (P2-0) |
| Block-AP or LoRA on a 2-layer 12B slice fits 15.75 GiB HBM | P2-0 train modes, running now; tiny run passes | pending (P2-0) |
| Google's QAT baseline loads in our harness | HF API, safetensors headers read by HTTP range: `google/gemma-4-12B-it-qat-q4_0-unquantized` (sha b6ed86275a) has the same 677 tensor names, shapes and dtypes (bf16) as `google/gemma-4-12B-it` | go |
| a local-error ranking of tensors predicts KL (H5) | not checkable without the runtime; P2-2b (Spearman, repo only) is the check | risk |
| MMLU-Pro resolves the fix differences | Part 1: about 2 to 2.5 points resolved at 2,500 items (P2-8) | risk: KL carries the decisions, MMLU only large gaps |

## Part 3: a fused 4-bit decode kernel, then vLLM TPU

| assumption | checked how | verdict |
|---|---|---|
| a Pallas kernel on v5e can load packed int4 (or unpack 4-bit codes from int8), look up 16 entries and apply per-block scales inside the matmul loop | survey `results/probe/p30_vllm_tpu_survey.md` (running) | pending |
| vLLM TPU supports 4-bit weight formats on v5e, and which kernels run them | same survey | pending |
| a custom Pallas kernel can be plugged into vLLM TPU | same survey | pending |
| a 4-bit Gemma 4 12B checkpoint servable by vLLM exists | HF API: `google/gemma-4-12B-it-qat-w4a16-ct` (sha 1d2c2d7f24), compressed-tensors pack-quantized, int4 symmetric, group 32, targets Linear, lm_head ignored | go (checkpoint exists; TPU support pending the survey) |
| the XLA baseline it must beat is known | Part 1 T0a / P1-E5: int4 per-channel 0.085 ms, block 32 0.121, block 128 0.161, bf16 0.209 (8192^2, 8 tokens) | go |

## Part 4: agent search under a KL budget, objective = measured decode latency

| assumption | checked how | verdict |
|---|---|---|
| KL is not additive across tensors, so an agent can beat an ILP over per-tensor costs | Part 1 data: int4 g64 bf16 on one type at a time (E5) sums to 0.186 (down 0.047, kv 0.038, o 0.031, gate 0.023, up 0.022, k 0.013, q 0.012); all types together 0.200. At type granularity KL is about 7% super-additive: close to additive | risk: an additive ILP is a strong baseline; the agent's edge has to come from finer granularity (per layer), interactions at high bit-drop, or the latency side, and must be shown, not assumed |
| measured latency per shape and format is available as the objective | Part 3's per-shape latency table | depends on Part 3 |
| vLLM TPU can serve a model with different formats per layer, so the agent's recipe can be served | survey question 5 (running) | pending; if not, Part 4 ends on microbenchmarks / JAX only (decided at its Gate A) |
