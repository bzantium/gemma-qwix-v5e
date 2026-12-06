# F3: fresh reader on the rendered page (2026-12-06, after the owner's title and F2 fixes)

Result: point is the promise (rotate first with GPTQ; rotation alone barely helps int4, hurts
MXFP4; without GPTQ keep the top 0.5% rows exact). Not a straight read: skimmed from "GPTQ turns the
contest around" to the end of the rotation section (side checks). Cover judged NOT to carry the
point under the new title: the even row reads "rotation fixes it", nothing shows "alone isn't enough".
F1 pass now (KL set up). F2 partial (why these formats on a TPU). F3 walls fine but NaN buried.
F4 slight overclaim ("because it turns..." stated as cause).

Changed (post, commit 9555e46):
- The two TPU walls (GPTQ memory, NaN from bf16-pass f32 matmuls) told in place, before the stacking question.
- Gemma 4 layer naming for k/v cut to "every key and value projection".
- The comparison rule stated (best targeted row on the pick windows, then the paired difference on the score windows).
- 32-wide rotation aside cut (stays in results.md P2-4b); BRQ kept as one parenthetical.
- "What the diagnosis bought": the mechanism marked as my reading from local errors.

Left, and why:
- Cover vs the new title: the owner chose cover B before picking the title; raised to the coordinator for Gate B.
- k/v localization not tied to the fix: stated as open; no claim to add without a run.
- 0.5% vs 1% sizes: each is now named where used (D7).
