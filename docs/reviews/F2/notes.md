# F2: fresh reader on the rendered page (2026-12-06)

Reader got the Reader line and the rendered page only (local preview, desktop light screenshots).
Result: point is the promise, cover carries the point, but not a straight read (skimmed after the
stacked tables). Reader's full answer: reader.json (summary below).

Changed (post, commit a93f5f6):
- KL set up in the opening sentence; the window split reworded ("picked on 16 windows and scored on 48 others").
- Intro now sets up the twist for the owner's title: the rotation barely helps on its own, then GPTQ enters.
- Rotation setting moved out of mid-sentence.
- Paragraph after the stacked tables: NVFP4-like side comparison cut (stays in results.md P2-4);
  MMLU-Pro is its own short paragraph saying plainly what resolves, and that the recommendation rests on KL.
- Lessons: "rotate first" bullet notes its MMLU-Pro gain is within noise; "Diagnose before picking
  the fix" (read as a slogan) reworded to "Check a diagnosis end to end before acting on it".
- Contribution paragraph: QAT comparison notes the checkpoint at its own block-32 grid is better.

Left, and why:
- KL-vs-down_proj tension and "rotation alone raises local error yet int4 KL falls": both stated
  as open in the text; no new claim to add (D7).
- k/v projection naming of Gemma 4 layers: kept short; the figure labels them.
- NaN and memory walls kept brief: the owner asked for fewer side details (posts-fewer-comparisons).
- TL;DR number density: left for the owner at Gate B.
