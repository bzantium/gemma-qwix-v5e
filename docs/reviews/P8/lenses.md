# P8 lens outputs (verbatim claims and actions, condensed evidence)

## method

1. high, experiment, body: hook "5x slower than int8" compares XLA at true M = 1 with a kernel that pads to 8 rows; padded per-block dot is much faster on wide shapes (gate_up 0.765 vs 0.225, down 0.762 vs 0.224, q_global 0.423 vs 0.132, o_global 0.412 vs 0.139); best-of gives about 42 vs 24 ms (1.8x). Action: best of {M=1, padded 8} x {dequantize, per-block dot}, plus qwix's tiled dot_general as the library row. Cost about 10 min TPU.
2. high, code, repo: x is a closure constant in the scan, so rot(x) and the x-sums can be hoisted; hadamard_only sits at or below noop and blockdot+had is sometimes faster. Action: per-step x, check HLO, rerun rotation rows. Cost about 15 min.
3. medium, scope, repo: Part 4 gate (3) needs kernel rows for int4 pc / g32; kernel hard-codes BLK = 128 asym. Action: make the kernel generic (+1 to 1.5 h) or say only g128 has a kernel row.
4. medium, experiment, repo: H12 is weight arithmetic and overstated (s and zs bf16 = 0.531 B/param, about 7.27 GiB, 4.76 freed); the batch ratio is set by Tunix's `use_sliding_window_kv_cache = False` default (about 2.5 GiB per 8k sequence: int8 batch about 1, int4 about 3). Action: pin the ring cache, log KV bytes per sequence and free HBM, test measured max batch against the prediction.
5. low, experiment, repo: kernel rel. error 0.0036 vs XLA 0.0017 (zs rounded to bf16); P3-6 has no pass threshold. Action: KL kernel vs XLA under 5% of the recipe's KL, token agreement at least XLA's self-agreement; else zs in f32.

## promise

1. high, experiment, body: int4 per channel through plain XLA already beats int8 per shape (gate/up 0.094 vs 0.111; down 0.093 vs 0.110) and the first-cut kernel (0.139); missing from the whole-model rows; nothing states the quality cost of dropping the blocks. Action: add int4 pc XLA end to end and a sentence (with KL) on why the recipe pays for g128. Cost about 0.3 h + one KL run.
2. medium, experiment, body: tokens/s only at batch 1 and 8 with 256-token prompts; the larger batch int4 allows is never shown as throughput, nor KV-read dilution at 8k. Action: tokens/s at 8k at int8's and int4's max batch. Cost about 0.3 h.
3. medium, experiment, repo: tokamax gmm_v2 (int4 g32, fused on v5e) not timed. Action: time it at gate/up and down, batch 1 and 8; repo table, at most one sentence. Cost about 0.2 h.
4. low, code, repo: the whole-model XLA loop may hoist dequantize or keep bf16 copies. Action: peak HBM vs packed size and an HLO grep.

## scope

1. high, scope, repo: P3-5 grid about 200 cells x 3 repeats for 0.5 h, mostly feeding no sentence; bf16/int8 have no kernel; rotation crossing doubles the grid for a per-shape constant. Action: XLA rows for bf16/int8, kernel rows only from the journey's kernel (g32/pc only via a block-size parameter), rotation once per K.
2. medium, scope, repo: P3-2 has no stop rule. Action: stop at 1.4x int8 projected, two steps under the spread, or 3 h; named causes are the ceiling.
3. medium, scope, repo: fused-rotation prologue unconditional; P3-3/P3-4 duplicate. Action: merge; fuse only if the separate op costs over 5%.
4. low, scope, repo: P3-1's XLA + rotation row feeds no sentence. Action: drop.
5. low, scope, repo: P3-8 NVFP4-like is a side comparison. Action: park; P33's bytes give one sentence.
