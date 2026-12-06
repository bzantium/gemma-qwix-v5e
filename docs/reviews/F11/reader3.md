Fresh reader report: "Slower Than int8: Making 4-bit Gemma 4 Pay Off on a TPU v5e"

(a) Cover and title: The title is a good hook. It promises a twist: the 4-bit model starts slower than int8, and something fixes that. The cover shows two conveyor belts. On the top one, codes get unpacked into big blocks before they reach "compute", and one result comes out. On the bottom one, unpacking happens inside compute, more codes go in and three results come out. I expect the post to claim that unpacking 4-bit weights inside the matmul makes int4 faster than int8. Yes, I would click.

(b) What I remember: unpacking and scaling the 4-bit weights inside a Pallas kernel lets int4 read HBM as fast as int8 does. That turns 0.58x int8 into 1.68x, which is exactly what the byte ratio predicts. The second thing I remember is that the per-matmul benchmark put a "wall" in front of the author that wasn't really there.

(c) Where I got lost:
- "Putting the weight on the other side of the matmul (computing the transposed product)" is never explained. I couldn't tell what it changes.
- I couldn't picture the "one separate slab per grid step" for the scales. What is the slab's shape, and why is it always legal?
- The first kernel's blocks were "1024 by 2048", but it never says which side is the input dimension.
- At batch 8 the steps are "more than the extra cache reads account for", but the reason is left hanging.
- The benchmark sums (29, 24.4, 21.0, and XLA at 42) sit next to the real 35.54. It is flagged, but on a first read I briefly mixed up the two scales.
- "Rotated layers" and "online" assume Part 2. That is fine for me.

(d) Where I skimmed: the batch-8 paragraph under the table, then "What half the bytes buy in memory" and "Were the blocks worth keeping?". After the whole-model reveal, the story turns into a run of side checks: the rotation cost, KV memory, per-channel KL. Each one is short and answers a fair question, but it reads more like a checklist than a story. "The rotation's bill" is the best of them because it states a plan up front (5%) and then the outcome.

(e) The cover carries the fused-unpack mechanism well. It does not carry the twist (slower than int8 at first) or the misleading benchmark. It is good enough.

F1: The first number (0.161 vs 0.209 ms) comes with enough setup: one matmul, with group-128 scales, against bf16. The opening line "Part 2 ended with a recipe..." does not stand alone as a hook. The real hook is "decoded at 0.58x int8's speed", at the end of the second paragraph. That line would work better earlier.

F2: Yes. The author wanted int4 to pay for itself in speed and memory. What was missing was a way to run the block-scaled format quickly, since XLA falls back to dequantize-then-multiply or one small matmul per block.

F3: The walls come in a believable order, each with its fix:
1. XLA is slow, so write a kernel.
2. 32-bit unpacking, fixed with the exponent trick.
3. Block alignment for the scales, fixed with slabs and bigger blocks.
4. A plateau, ended by the stop rule.
5. The false MXU wall, dissolved by timing the whole model.

No feelings are invented. "Discouraging" is mild and earned. The gap in the microbenchmark is honestly left open.

F4: The last heading "What int4 buys on a v5e" stays within what was measured, and the last paragraph scopes out prefill, other models and other TPUs. "Pointed at a wall that wasn't there" leans toward a slogan but is backed by the numbers. The lessons don't overclaim.

F6: Yes, the cover is a picture with no numbers in it.

Reads straight through: yes.