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

## Part 3: what int4 buys at decode on v5e (revised 2026-12-06: no vLLM)

The vLLM rows of the first survey stay below as history; the owner dropped vLLM from Part 3 on
2026-12-06 (the survey had found serving Gemma 4 12B on vLLM TPU v5e blocked).

| assumption | checked how | verdict |
|---|---|---|
| a Pallas kernel on v5e can take int4 codes, unpack them in VMEM and apply per-block scales and zero points per 128-row block | P31 (CPU interpret, both carriers match a float reference) and P32 on the runtime: compiles and runs at every shape with N a multiple of 512, 1.1x to 5x faster than XLA's int4 g128 | go |
| the first-cut kernel already beats int8 | P32: no; 0.139 vs 0.111 ms on gate/up at batch 1 (int8 per channel), 0.055 vs 0.053 on q/kv | risk: the journey has to find about 2.5x on the big shapes to reach the ideal |
| N = 3840 shapes (o, down) fit the int32 carrier | P32 skipped them (tile widths 1024/2048 do not divide 3840) | risk, small: needs tile 1280 or 1920 (3840 = 3 x 1280), or packing along K |
| XLA int4 g128 is the slow path the story assumes | P32: about 5x slower than int8 summed over the model at batch 1, 2x at batch 8 | go (a strong hook; H9 confirms it end to end) |
| the online Hadamard is cheap | P32: alone it times at the per-step overhead; no measurable change in front of the XLA matmul | go at shape level; the whole-model cost (192 extra small ops per token) is H11 |
| a resident 12B decode loop with KV cache exists in JAX | Tunix main 29989b5 has a sampler with KV cache (`tunix/generate/sampler.py`) and the Gemma 4 model; Part 1/2 used only the layer-streamed forward | risk: the harness is new work (P3-1); weights must be swapped for packed int4 + scales and the linear calls routed to the kernel |
| int4 weights fit with room | P33: 7.15 GiB int4 g128 + bf16 embedding; int8 12.03 GiB (fits, little room for KV/batch) | go |
| NVFP4-like lookup in the kernel | no prior Pallas kernel does a 16-entry select (survey Q6b) | optional, repo only, margin only |
| compute fits the balance | about 40 units at 13:55 UTC, 3.4 units per hour of runtime life; plan about 29 units | risk: tight; the runtime's idle burn during drafting is outside the cap |

### History: the first survey (vLLM included)

| assumption | checked how | verdict |
|---|---|---|
| a Pallas kernel on v5e can load packed int4, look up 16 entries and apply per-block scales inside the matmul loop | source survey `results/probe/p30_vllm_tpu_survey.md` (tpu-inference 2a7490cb, tokamax a552728e, jax 0.11.2): int4 tiles loaded and dequantized in VMEM (tokamax `gmm_v2`) and per-block scales inside the matmul loop (`gmm_v2`, tpu-inference `blockwise_kernel.py`) both exist; no existing kernel does a 16-entry lookup (E2M1 is used only as a native fp4 dtype with fp8 activations, which v5e lacks) | go for int4 g128; risk for NVFP4-like (the lookup is new work, its cost unknown) |
| vLLM TPU supports 4-bit weight formats on v5e, and which kernels run them | same survey: JAX path supports compressed-tensors W4A16 (int4 symmetric); on v5e group < 128 runs the fused `gmm_v2` Pallas kernel, group >= 128 and per-channel fall back to XLA dequantize-then-matmul; AWQ only on the vLLM (torchax) path as XLA dequantize-then-einsum; no GPTQ; MXFP4 and NVFP4 documented for v7 only. v5e has no CI or benchmark coverage (issue #3543) | go for int4 W4A16 g32/g64; note group 128 is exactly the slow path |
| a custom Pallas kernel can be plugged into vLLM TPU | same survey: no registration API (fixed method tables, platform whitelist); least invasive hook inferred from code, untried: patch `WNA16LinearMethod.apply_jax` from a `vllm.general_plugins` entry point; it must accept the loader's fixed layout (unpacked int4 [in,out] + fp32 scales) and every precompiled batch shape | risk |
| Gemma 4 12B can be served by vLLM TPU on v5e-1 at 4 bits | same survey: the HF architecture `Gemma4UnifiedForConditionalGeneration` is not on tpu-inference's JAX model list, so it falls to the vLLM path where W4A16 raises NotImplementedError (PR #3487 open); bf16 does not fit 16 GiB; loading text-only as `Gemma4ForCausalLM` via hf_overrides is untested; head-dim-512 global layers have no v5e attention tuning; issue #3360 (256K-vocab model fails to boot on v5e-1 with default memory settings) | blocker as of these SHAs; recheck at Part 3's Gate A (PR #3487, the text-only override) |
| a 4-bit Gemma 4 12B checkpoint in a vLLM format exists | HF API: `google/gemma-4-12B-it-qat-w4a16-ct` (sha 1d2c2d7f24), compressed-tensors pack-quantized, int4 symmetric, group 32 (the fused-kernel side of the v5e split), targets Linear, lm_head ignored | go (checkpoint); serving blocked as above |
| the XLA baseline it must beat is known | Part 1 T0a / P1-E5: int4 per-channel 0.085 ms, block 32 0.121, block 128 0.161, bf16 0.209 (8192^2, 8 tokens) | go |

## Part 4: agent search under a KL budget, objective = measured decode latency

| assumption | checked how | verdict |
|---|---|---|
| KL is not additive across tensors, so an agent can beat an ILP over per-tensor costs | Part 1 data: int4 g64 bf16 on one type at a time (E5) sums to 0.186 (down 0.047, kv 0.038, o 0.031, gate 0.023, up 0.022, k 0.013, q 0.012); all types together 0.200. At type granularity KL is about 7% super-additive: close to additive | risk: an additive ILP is a strong baseline; the agent's edge has to come from finer granularity (per layer), interactions at high bit-drop, or the latency side, and must be shown, not assumed |
| measured latency per shape and format is available as the objective | Part 3's per-shape latency table | depends on Part 3 |
| vLLM TPU can serve a model with different formats per layer, so the agent's recipe can be served | `results/probe/p30_vllm_tpu_survey.md`, Q5: compressed-tensors per-group targets and ignore lists are honoured, so int4 + bf16 mixes are expressible; an int8 + int4 + bf16 mix fits neither path (JAX path has no int8, vLLM path no W4A16); qwix per-module rules can express it but quantize a bf16-loaded model at load time (peak memory on 16 GiB unknown); and the 12B itself is blocked (Part 3 row) | risk to blocker: plan Part 4 to end on microbenchmarks / JAX, with vLLM as an upside, decided at its Gate A |
