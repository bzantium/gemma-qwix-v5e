# Notes

Working notes and plans. Not for readers; move to archive/ before the repo goes public if they
are noise.

## Parked threads

Interesting questions that don't serve this post's promise. One entry each:

### QUESTION

- **Seen so far:** WHAT THE RUNS SHOWED, WITH RESULT IDS
- **Next experiment:** WHAT WOULD ANSWER IT
- **Why parked:** HOW IT FALLS OUTSIDE THIS POST'S PROMISE
- **Own post?** COULD IT CARRY A POST OF ITS OWN, AND FOR WHICH READER

## Parked threads

### Agent loop for per-layer mixed precision under a quality budget (un-parked 2026-12-05 as Part 4; parked again 2026-12-07, owner ended the series at Part 3)

- **Part 4 as planned (brief.md):** under a KL budget, does an LLM agent proposing per-layer
  format/bits/method minimize measured v5e decode latency better than greedy sensitivity, ILP and
  random search at equal eval count? Its gate failed on additivity (per-shape sums predict 1.10x or
  1.51x, the full model runs 1.68x), so the objective would need end-to-end latency per candidate
  or the bytes axis.

- **Seen so far:** nothing yet.
- **Next experiment:** an agent proposes per-layer int4/int8 maps, scored by KL on 16 windows,
  minimizing bytes under KL <= budget; compare with the greedy keep-k from E4.
- **Why parked:** the greedy keep-list answers the post's question; an agent adds a second topic.
- **Own post?** maybe, for readers building automated compression pipelines.

### Does Google's QAT checkpoint transfer to NVFP4-like storage? (parked 2026-12-06)

- **Seen so far:** nothing run. Part 2 re-quantizes the QAT checkpoint to int4 g128 only.
- **Next experiment:** RTN the QAT weights to E2M1/16/E4M3 and compare KL with RTN of the bf16
  model at the same format.
- **Why parked:** the owner agreed it does not change the Part 2 story.
- **Own post?** no; a repo row if a later part needs it.

### W8A8 / W4A8 prefill and speculative decoding on v5e (parked 2026-12-06)

- **Seen so far:** nothing run. v5e runs int8 x int8 at 350 TOPS (Part 1), so int8 activations
  could speed prefill; google/gemma-4-12B-it-assistant could serve as a draft model.
- **Why parked:** arc review: neither is about the scale cost that ties the series together.
- **Own post?** maybe, a serving-speed post later.

### Per-layer 16-entry codebook (SqueezeLLM-style) as a fifth format

- **Why parked:** a method more than a number format; Part 1 keeps four element formats (P2-7).

### Block-AP on MXFP4 (parked 2026-12-06, review P5)

- **Seen so far:** nothing run. H8 trains int4 g128 only (brief); `q/blockap.py` keeps 16-level
  integer windows, so MXFP4 needs an E2M1 straight-through grid and power-of-two scale learning.
- **Next experiment:** Block-AP on MXFP4 GPTQ + Hadamard (score KL 0.074), same stop rule.
- **Why parked:** H8 is int4 only; story A is decided by PTQ rows.
- **Own post?** no; a repo row if a later part needs it.

### Block-AP with a normalized objective (parked 2026-12-06)

- **Seen so far:** at W 2e-5 / S 1e-4 Block-AP on GPTQ + Hadamard made int4 g128 worse (KL 0.046 ->
  0.154, MMLU-Pro -1.8); 29 of 48 layers trained, all but one in layers 20-47. On layers 0-2 the
  held-out loss improves only at W 2e-6 / S 1e-6 (0.984, 0.988, 0.971).
- **Next experiment:** the rotated line at W 2e-6 / S 1e-6 (about 50 min, about 4 units with the
  server restart); if it still hurts, per-token MSE divided by the teacher's per-token squared
  norm.
- **Update 2026-12-06:** the lower-rate rerun ran (owner go): all 48 layers trained, KL still
  +0.027. Still parked: the normalized objective, and why the tuned model's NLL fell below bf16's.
- **Why parked:** H8 is decided (hurts at both rates); the owner approved a single rerun.
- **Own post?** no; a section in Part 2 if run.

### vLLM TPU serving of the 4-bit 12B (parked 2026-12-06, owner dropped it from Part 3)

- **Seen so far:** zero-unit survey `results/probe/p30_vllm_tpu_survey.md`: the 12B's HF
  architecture is not on tpu-inference's JAX path, W4A16 raises on the vLLM path (PR #3487), group
  128 takes the XLA slow path on v5e, no plug-in API for a custom kernel.
- **Next experiment:** recheck PR #3487 and a text-only `Gemma4ForCausalLM` override; serve
  `google/gemma-4-12B-it-qat-w4a16-ct` on one v5e-1.
- **Why parked:** owner decision 2026-12-06; Part 3 stays in JAX.
- **Own post?** maybe later, a serving post once the 12B boots on vLLM TPU.

### Why per-shape decode microbenchmarks do not add up to the model step (parked 2026-12-07)

- **Seen so far:** P3-5 / P3-7 (results.md). Summed over the 48 layers, the kernel / int8 ratio
  is 1.10 with stacked weights in a scan and 1.51 with separate arrays, against 1.68 in the
  whole model. Both harnesses carry a 0.02 to 0.04 ms per-op floor; subtracting it does not fix
  the ranking. The whole model runs both paths at about 626 GB/s.
- **Next experiment:** profile one decode step (xprof) for int8 and the kernel and compare each
  fusion's time with its isolated microbenchmark; check whether int8's XLA dots fuse with their
  neighbours differently in the scan harness.
- **Why parked:** the post's speed claims use whole-model numbers only (brief, Part 4 gate
  result); the cause does not change any post sentence. Part 4's fate is the owner's call.
- **Own post?** maybe, for readers who tune kernels from microbenchmarks.

### A VPU matrix-vector path for batch-1 decode (parked 2026-12-07)

- **Seen so far:** nothing run; idea in "Part 3, P3-2 causes" below.
- **Next experiment:** broadcast the x row, multiply and accumulate over sublanes without the MXU;
  time at the four K values against the kernel.
- **Why parked:** outside P3-2's (a)-(d) per the stop rule; the whole model is already at the
  same effective bandwidth as int8.
- **Own post?** no, a section of a kernel post at most.

## Part 3, P3-2 causes beyond (a)-(d) (2026-12-06)

- RETRACTED (microbench artifact, journal Round 44; in the full model the kernel reads HBM at int8's rate): The kernel's wall at batch 1-8 is the dot, not HBM: on gate_up at M = 1 the full kernel takes
  0.077 ms over the scan floor, unpack alone 0.058, dots alone on a constant tile 0.061, while the
  int4 bytes alone would take 0.036 ms (s3-diag rows in results/probe/p3_2). XLA's int4 per channel
  sits at the dot-only time. Per-channel and g128 cost the same, so per-block scaling is not the cost.
- Tried and dropped: weight tile as the streamed operand (y^T = W^T x^T, s4-orientation rows),
  slower on every shape (gate_up dot alone 0.117 vs 0.084 ms).
- Not available: three-deep weight buffering (`pl.Buffered(3)`): this Mosaic lowering supports
  only single and double buffering (jax 0.11.2).
- Parked idea (Part 4 or later): a VPU matrix-vector path for batch 1 (broadcast x row, multiply,
  accumulate over sublanes) would not go through the MXU at all; at about 2 to 4 VPU ops per
  weight it could approach the bytes floor. Not tried: outside (a)-(d) per the P3-2 stop rule.
