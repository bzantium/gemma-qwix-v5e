# Plan review P8 (Part 3 Gate A, 2026-12-06)

Three independent lens reviewers (method, promise, scope) read the Part 3 sections of brief.md,
plan.md and feasibility.md, the probe code and data (q/w4kernel.py, results/probe/p31-p33) and,
for promise, Part 2's post ending. The Workflow tool was not available in this session, so the
lens prompts of `workflows/review.js` ran as subagents. Skeptic checks were done in-session:
the two method highs were tested by rerunning the probe (P32 v2, `results/probe/p32/p32_v2.jsonl`),
the Tunix KV-cache default was read in source, the rest against the files. 14 findings, all
confirmed (some resized); decisions are ledger rows P8-1..P8-14. Raw lens outputs: `lenses.md`.

| id | lens | kind | sev | where | finding (short) | skeptic check | decision |
|---|---|---|---|---|---|---|---|
| P8-1 | method | experiment | high | body | XLA int4 g128 at batch 1 timed at true M = 1 while the kernel pads to 8; padded XLA is much faster on wide shapes, so "5x slower than int8" overstates the hook | confirmed by P32 v2 (q global: 0.423 -> 0.136 ms with padding) | XLA baseline = best of {M = 1, padded to 8} x {dequantize, per-block dot}, plus qwix's own int4 tiled path as the library row; hook restated from P32 v2 |
| P8-2 | method | code | high | repo | rotation and x-sums could be hoisted out of the scan (x was loop-invariant) | P32 v2 gives each step its own x: rotation alone still times at the per-op floor (0.018 to 0.021 ms vs noop 0.017 to 0.021) | harness fixed (v2); per-shape rotation claim restated as "below the per-op floor at shape level"; H11 stays whole-model |
| P8-3 | method | scope | medium | repo | Part 4 gate (3) needs kernel rows for more than g128 asym; kernel hard-codes block 128 asym | confirmed (BLK constant, asym only) | kernel takes block size and sym/asym as parameters (g32 via scale applied to the dequantized tile in VMEM); kernel rows for int4 g128 asym, g32 sym, per channel; int8 and bf16 XLA only; +0.5 h |
| P8-4 | method | experiment | medium | repo | H12 is arithmetic, overstated (kernel stores s and zs in bf16: 0.531 B/param, not 0.520) and its batch ratio is set by Tunix's KV layout (`use_sliding_window_kv_cache = False` by default: about 2.7 GB per 8k sequence) | confirmed in `tunix/models/gemma4/config.py:199` | ring cache on and stated; log free HBM and KV bytes per sequence; H12 tests measured max batch against free HBM / KV per sequence; the kernel stores z as 4 bits (true Part 2 bytes) as a journey step |
| P8-5 | method | experiment | low | repo | no pass threshold for kernel = XLA | fair | threshold fixed now: kernel-vs-XLA KL under 5% of the recipe's KL (0.046) and greedy-token agreement at least the XLA path's run-to-run agreement; else zs in f32 |
| P8-6 | promise | experiment | high | body | int4 per channel through XLA (no blocks) already beats int8 per shape and the first-cut kernel; the end-to-end rows omit it, and nothing says why the recipe pays for g128 blocks | confirmed (P32: gate/up 0.094 vs int8 0.111 vs kernel 0.139) | add int4 per channel XLA to the whole-model rows, and its quality: KL of int4 per channel RTN and GPTQ + Hadamard (QuaRot's layout) on the Part 2 harness. If per-channel GPTQ + Hadamard is within the recipe's KL interval, the promise changes (stop and ask) |
| P8-7 | promise | experiment | medium | body | H12 in GiB only; no tokens/s at the larger batch int4 allows, nor at 8k with KV reads | fair | one row: tokens/s at 8k context at int8's max batch and int4's max batch |
| P8-8 | promise | experiment | medium | repo | existing kernel (tokamax gmm_v2, int4 g32) not timed | fair | time gmm_v2 at gate/up and down, batch 1 and 8, if the call works within 0.2 h; at most one sentence; first cut if the margin shrinks |
| P8-9 | promise | code | low | repo | whole-model XLA loop may hoist dequantize or hold bf16 copies | fair | record peak HBM vs packed size and grep the compiled HLO for the dequantize / per-block dot inside the loop |
| P8-10 | scope | scope | high | repo | P3-5 grid about 200 cells, mostly feeding no sentence, budgeted 0.5 h | confirmed | trimmed: XLA rows for bf16 / int8; kernel rows from the one parameterized kernel; rotation timed once per K and added, not crossed with every cell |
| P8-11 | scope | scope | medium | repo | kernel journey has no stop rule | fair | stop at the first of: per-shape sum projects 1.4x int8 at batch 1; two steps in a row under the spread; 3 h of P3-2 wall time. Named causes are the ceiling (unpack ops, layout/tiling, zero point storage, pipelining); others parked |
| P8-12 | scope | scope | medium | repo | fused-rotation prologue planned unconditionally; P3-3 and P3-4 duplicate runs | fair | merged: one paired whole-model set (no rotation, rotation as a separate op); fused prologue only if the separate op costs over 5% of the step |
| P8-13 | scope | scope | low | repo | XLA + rotation row in P3-1 feeds no sentence | fair | dropped |
| P8-14 | scope | scope | low | repo | P3-8 NVFP4-like is a side comparison | fair | parked (notes.md); P33's bytes give the one sentence if needed |
