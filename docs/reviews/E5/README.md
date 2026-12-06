# Experiments review E5 (round P5 in the ledger; Part 2, 2026-12-06, after the story-A verdict)

The Workflow tool was not available, so the three lens prompts of `workflows/review.js` (method,
repro, scope) ran as independent subagents with every ledger line as `known`; skeptic subagents
then checked the high and medium findings, one batch per kind. Raw lens outputs: `method.json`,
`repro.json`, `scope.json`; merged list `all.json` (idx used below).

| idx | lens | kind | lens severity | skeptic | ledger |
|---|---|---|---|---|---|
| 0 | method | experiment | high | real, medium, body | P5-2 |
| 1 | method | experiment | high | real, high, body | P5-1 |
| 2 | method | text | medium | real, low, repo | P5-7 |
| 3 | repro | text | medium | real, medium, body | P5-3 |
| 4 | repro | code | medium | real, medium, repo | P5-5 |
| 5 | repro | code | low | not sent | P5-9 |
| 6 | repro | text | low | not sent | P5-10 |
| 7 | repro | text | low | not sent | P5-11 |
| 8 | scope | scope | medium | real, medium, repo | P5-6 |
| 9 | scope | text | medium | real, medium, body | P5-4 |
| 10 | scope | scope | low | not sent | P5-8 |

idx 0 and 3 name the same problem from two kinds (experiment and text); no new run was needed for
either. Nothing was refuted. One experiment gap enters the plan (P5-1, about 2 units, inside the
cap); the rest were fixed in the docs and scripts the same day.
