# D7: draft review, round 2 (2026-12-06)

Round a ran two lenses (blind reader, facts) on the draft with the Block-AP section. Then the owner
cut Block-AP from the post (H8 moved to `repo`), so round b re-reads the cut draft.

## Round a, reader lens

| # | sev | gap | action |
|---|---|---|---|
| 1 | medium | localization (kv) and cause (loud inputs, most uneven on down_proj) do not connect | said in the post that why the loss per byte lands on k/v rather than down_proj is not pinned down |
| 2 | medium | targeted fix at 0.5% under RTN but 1% in the GPTQ stack, unexplained | "1%, the middle size; GPTQ with 0.5% was not run" |
| 3 | low | TL;DR omits that AWQ scores slightly higher on int4 MMLU-Pro | added "(AWQ scores slightly higher on int4)" |
| 4 | low | GPTQ setup narration breaks the flow | already one sentence after D6; left |
| 5 | low | mechanism figure labels one of two orange bars; "set its scale" conflicts with "large weights are not the problem" | figure title and label plural, alt text fixed; "set its scale" replaced |

## Round a, facts lens (paired checks rerun locally, same numbers)

| # | sev | gap | action |
|---|---|---|---|
| 1 | medium | "rotation alone makes it worse" is false for int4 RTN end to end: KL -0.010 [-0.019, -0.002] | TL;DR, RTN and rotation text now say it helps int4 a little and hurts MXFP4; local error rise is all q and k; results.md P2-4 line |
| 2 | medium | MXFP4 GPTQ + Hadamard "passes" NVFP4-like RTN only on KL; MMLU-Pro -1.92 [-3.32, -0.48] | "on KL", MMLU-Pro gap stated; results.md line notes cross-runtime |
| 3 | low | AWQ also resolves over the re-quantized QAT row on MMLU-Pro (+1.64 [0.20, 3.08]) | sentence reworded; results.md line |
| 4 | low | "AWQ strongest on MMLU-Pro" includes rows never run on MMLU-Pro | limited to rows with a run, within noise of targeted 1% |
| 5 | low | "rotation came last" is true only for MXFP4 | "last for MXFP4 and third for int4" |

## Round b (cut draft: no Block-AP; new ending; title "Helps ... Most With GPTQ")

| # | sev | gap | action |
|---|---|---|---|
| 1 | medium | the ending reopened what Part 1 measured ("unpacked anyway", decode gain as an open question) | ending now cites Part 1's decode matmul timing (int4 g128 0.161 ms vs bf16 0.209 ms, scales giving back much of the saving) and asks what a kernel wins back and what the online rotation costs; no results promised |
| 2 | low | "only AWQ ... is resolved" read as all 4-bit pairs; gains over RTN are resolved too | "apart from the gains over RTN, only AWQ's lead ..." |
| 3 | low | "has to be applied to every rotated layer" overstates in general (QuaRot folds some rotations) | "In this recipe the rotation's transpose is applied to the input of every rotated tensor" |

Coordinator check (same round): "Only With GPTQ" overstated int4, where rotation alone helps
slightly. Title now "Why Rotation Helps 4-bit Gemma 4 Most With GPTQ"; section heading "works best
with GPTQ"; every rotation-alone sentence reread against p2_4_arms.tsv and p2_h6rot_types.tsv.
No training reference remains in the post. Round b came back with no high gaps: draft review done.
