I read the rendered page, the cover and both figures, and edited nothing.

**(a) Cover and title.** The title, "Slower Than int8: Making 4-bit Gemma 4 Pay Off on a TPU v5e", promises a turnaround: int4 starts out losing to int8, then a fix makes it win. The cover shows two conveyor belts. On the top one, codes are unpacked into big tiles before compute and one output comes out. On the bottom one, unpacking happens inside compute and three outputs come out. So I expect the claim to be "fuse the dequant into the matmul and 4 bits finally pays." As someone coming from Part 2, yes, I would click.

**(b) What I remember.** A fused Pallas kernel takes int4 from 0.58x int8 to 1.68x, which matches the bytes ratio, and a per-matmul microbenchmark nearly convinced the author there was an MXU wall that did not exist.

**(c) Where I got lost.**
- **1.12x to 1.10x:** the benchmark is 1.12x int8 after bigger blocks, then the final kernel is 1.10x after a change that was kept. It reads like a regression nobody explains.
- **Benchmark baseline:** "These sums run higher than the real decode step" is said once. Only at the reveal did I see that int8 is 23 ms on the benchmark and 20.66 ms for real.
- **Swapped operands:** "the weight block streams through the MXU as the left side" assumes you know MXU operand roles.
- **Scale slab:** the reshape paragraph is dense. Three rules are stacked in it: multiples of 8 rows, 30 scale rows, and the slab loaded whole.
- **Batch 8:** "4 ms longer, more than the extra cache reads account for" leaves the cause open.
- **Confidence interval:** "outside the recipe's confidence interval" refers to something defined only in Part 2.
- **Early side number:** the per-channel 16.47 ms at batch 8 shows up early as a side comparison. I didn't need it until the last section.

**(d) Where I skimmed.** First at the "How I measured" paragraph: the 24,954 tokens, KL 0.0021, 98.8% versus 0.0018 and 98.7% are side checks dropped into the story's setup. Second, after the results table. The rotation, memory and blocks sections are short and each has its own numbers, so the story becomes a list of results there. They stay readable because each answers a question raised in the intro.

**(e) Does the cover carry the point?** Half of it. It carries the fusion idea well. It does not carry the turnaround (slower, then faster) or the misleading benchmark.

**F1.** The first number, 0.161 vs 0.209 ms, is a recall from post 1 and arrives with little setup, inside a long recap sentence. The opening line, "Part 2 ended with a recipe...", is a recap, not a hook. The real hook is "The 4-bit model, with half of int8's weight bytes, decoded at 0.58x int8's speed." It stands alone and could open the post.

**F2.** Yes. The author wanted the speed and memory half of going to 4 bits. They lacked a path that didn't give the savings back through the block scales.

**F3.** Yes, the walls are in the order they were hit, each with its fix:
1. XLA is slow, fixed by the first kernel (29 ms).
2. Shift-mask-convert unpacking, fixed by the exponent trick (24.4 ms).
3. Scale alignment, fixed by the slab reshape and bigger blocks (21.0 ms).
4. The stall and stop rule, followed by the false MXU wall, fixed by timing the whole model (12.31 ms).

"Discouraging" is earned, and nothing feels invented. The 1.12x/1.10x confusion from (c) sits inside this sequence.

**F4.** The ending says "where the bytes say it should be." That holds at batch 1; batch 8 is 1.47x, and this is acknowledged earlier. The scope line (no prefill, no other models, no other TPU generations) is honest. "Pointed at a wall that wasn't there" is a bit slogan-like but backed by the results. No overclaim.

**F6.** Yes, the cover is a picture with no numbers. Both figures also match the text: the bit layout of 0x4300 OR q is correct, and the decode chart matches the table.

**Reads straight through? Yes.** It dips at the measurement paragraph and thins into separate results after the table, but nothing stopped me.