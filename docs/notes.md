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

### Agent loop for per-layer mixed precision under a quality budget (un-parked 2026-12-05: now Part 4)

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
