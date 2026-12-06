Fresh-reader report on "Slower Than int8: Making 4-bit Gemma 4 Pay Off on a TPU v5e"

(a) The title tells me 4-bit decodes slower than int8 on a v5e at first, and that the author fixed it. The cover shows two conveyor belts. On the top one, unpacking is its own station, big intermediate blocks follow it, and one output comes out. On the bottom one, unpacking sits inside compute and three outputs come out. So I expect the claim that fusing the unpack makes int4 fast. Yes, I would click: "Slower than int8" is a good surprise for someone coming from Part 2.

(b) What I remember: the matmul microbenchmark said 1.12x and blamed an MXU wall, but the whole model ran at 1.68x. In one sentence: XLA makes group-128 int4 slower than int8, and a fused Pallas kernel (exponent-trick unpack, scales applied to partial sums) brings it to the speed the bytes ratio predicts, 1.68x int8, with the rotation nearly free.

(c) Where I got lost:
- The baseline switches from bf16 (0.161 vs 0.209 ms in the opening) to int8 without saying why int8 is the bar to beat.
- These are undefined: "computing the transposed product", "the 8% spread between processes", and "a diagnostic run ... on a constant block".
- "Stored the scales split by grid step, one slab per step" is a skipped step. I could not picture why that makes any block size legal.
- "3,840 or 4,096 input rows" is never tied to the model's dimensions.
- Benchmark numbers vs real numbers confused me: XLA scores 42 ms on the benchmark but 35.54 ms in the real model. It is explained, but only after I had stumbled on it.
- Tunix is first named in the methods paragraph near the end.

(d) I started skimming after the decode reveal. "The rotation's bill", "What half the bytes buy in memory" and especially "Were the blocks worth keeping?" read as side checks with dense numbers (16.47, 21.19, 12.12, 0.064, 0.046, 40%). The methods paragraph is a list. The TL;DR repeats nearly every number before the story starts. Up to the reveal it is a story; after it, mostly a results appendix.

(e) Partly. The cover shows fusion, which is the method. It does not show the twist (slower first) or the misleading benchmark. "Half the bytes" is not visible either: the input cubes on both belts are the same size. Three outputs against one may also suggest more than 1.68x.

F1: Yes. The first number (0.161 vs 0.209) comes after its setup ("one decode-shaped matmul with group-128 scales"). "The 4-bit model, with half of int8's weight bytes, decoded at 0.58x int8's speed" works on its own as a hook.

F2: Yes. The author wanted the serving-time speed and memory payoff of Part 2's recipe and lacked a fast path: XLA's handling of the group scales ate the saving.

F3: The walls come in order, each with a fix: XLA slow, then kernel v1 held back by 32-bit-only elementwise math, fixed by the exponent trick; then block alignment, fixed by splitting the scales; then a plateau and the stop rule; then the false MXU wall, fixed by timing the whole model. The feelings are mild and earned ("discouraging"). Nothing seems invented. One loose end: the reason the microbenchmark misleads is left as an open question. That is honest, but unsatisfying.

F4: The ending holds. "What int4 buys on a v5e" restates measured results, and the scope note is careful. "Pointed at a wall that wasn't there" is close to a slogan, but it is backed by the results. "Group-128 blocks add almost nothing" is supported at batch 1 (1.5%). No overclaim.

F6: Yes, the cover is a picture with no number comparison. Its only weakness is the one in (e): it conveys fusion, not "half the bytes" and not the twist.

Reads straight through: yes. There is a dip at the "Fewer, larger grid steps" paragraph, and the last third reads like an appendix.