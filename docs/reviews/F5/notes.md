# F5: series revision readers, Parts 1 and 2 (2026-12-07)

Owner-approved revision plan (coordinator): read straight through, fewer numbers, more story; no new
runs, no repo number changes. Three rendered-page readers per post (local build), fixes after each.

Part 1 (PR #83, light touch): cut the not-timed/not-profiled asides; recipe section point first;
inference preamble cut; ending gives one v5e recipe with its trade stated (int4 is what v5e stores
natively, so it lands at MXFP4's KL), then the hand-off. Readers 1-3: point remembered in 2 of 3;
none read straight through; all skimmed "Measuring a model that doesn't fit" (method checks), left
as is under "light touch, no restructure".

Part 2 (PR #84): story-first intro and 4-bullet TL;DR; "closest to bf16 (lowest KL)" instead of
best/wins, MMLU-Pro noise stated with equal weight; why KL decides, and "resolved", defined once;
rotation section intuition first with counts in the figure alt; detour and cause test told
plainly; ending shortened, lessons qualified on KL, a TPU lesson (full-precision GPTQ math).
Readers 1-3: all remembered the promise and judged the cover to carry it; none marked straight
through; remaining notes: k/v localization not reused later, 0.5% vs 1% sizes, QAT row density.

Left for the owner: Part 1's method section density (restructure was out of scope); Part 2's k/v
thread (a finding the fix does not use; stated as open).
Counts (body before Further reading): Part 1 words 3142 to 2842, numbers 241 to 216; Part 2 words
2903 to 2423, numbers 190 to 124.
