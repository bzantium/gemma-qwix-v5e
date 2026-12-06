# D6: draft review, round 1 (2026-12-06)

Stage `draft`, lenses facts, reader (blind), craft, scope, run as subagents (no Workflow tool in
this session) with the prompts of `workflows/review.js`; skeptics on every high and medium gap in
two batches of five. 20 findings; all 10 high/medium confirmed (one partly: the bapdiag folder did
exist), severities as set by the skeptics. Ledger rows D6-1 to D6-13 (lows merged).

Blind reader's one sentence: "On Gemma 4 12B, most 4-bit loss comes from a few input channels with
huge activations: under plain rounding, keeping those weight rows exact is the best fix, but once
GPTQ is used a block Hadamard rotation wins in both int4 group 128 and MXFP4, because it spreads
the loud channels so GPTQ's error compensation can absorb them." That is the promise.

| ledger | lens | kind | severity (verified) | gist |
|---|---|---|---|---|
| D6-1 | craft | code | high | README Reproduce had no Part 2 commands |
| D6-2 | craft | text | high | MXFP4 Hadamard row not the picked arm (0.270 vs 0.226) |
| D6-3 | facts | text | high (skeptic raised from medium) | Block-AP blamed on the objective with one LR setting |
| D6-4 | reader | text | medium | title "Fixes" overclaims |
| D6-5 | facts | text | medium (from high) | AWQ's MMLU-Pro left out; "best row" |
| D6-6 | facts, reader | text | medium (from high) | QAT comparison caveats |
| D6-7 | facts | text | medium | NVFP4-like comparison mixes methods |
| D6-8 | scope | scope | medium | park the Block-AP rerun |
| D6-9 | scope | text | low (from medium) | verification spread through the story |
| D6-10..13 | all | text/code | low | wording, traceability, heading |

All acted on (ledger "action"). Next: optional D7 on the revised draft, then revise passes,
preview and the page fresh-reader loop.
