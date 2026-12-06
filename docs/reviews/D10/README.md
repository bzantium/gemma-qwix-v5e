# Draft review D10 (Part 3, 2026-12-07, first draft)

The Workflow tool was not available, so the four draft lenses of `workflows/review.js` (facts,
reader blind, craft, scope) ran as independent subagents with the P8 and E9 ledger lines as
`known`; two skeptic subagents then checked the high and medium findings (text and code: idx 0, 1,
5, 7, 10, 11, 12; scope: 6, 15, 16). Raw lens outputs: `facts.json`, `reader.json`, `craft.json`,
`scope.json`; merged list `all.json`; skeptic verdicts `verdicts_text.json`, `verdicts_scope.json`.

| idx | lens | kind | lens severity | skeptic | ledger |
|---|---|---|---|---|---|
| 0 | facts | text | medium | real, high, body | D10-1 |
| 1 | facts | text | medium | real, medium, body | D10-3 |
| 2 | facts | text | low | not sent | D10-5 |
| 3 | facts | text | low | not sent | D10-11 |
| 4 | facts | text | low | not sent | D10-8 |
| 5 | reader | text | medium | real, medium, body | D10-4 |
| 6 | reader | scope | medium | real, low, body | D10-6 |
| 7 | reader | text | medium | real, medium, body | D10-5 |
| 8 | reader | text | low | not sent | D10-12 |
| 9 | reader | text | low | not sent | D10-13 |
| 10 | craft | code | high | refuted (README section already in working tree; committed now) | D10-9 |
| 11 | craft | text | medium | real, low, body | D10-7 |
| 12 | craft | text | medium | real, medium, body | D10-2 |
| 13 | craft | figure | low | not sent | D10-14 |
| 14 | craft | text | low | not sent | D10-15 |
| 15 | scope | scope | medium | real, medium, body | D10-8 |
| 16 | scope | scope | medium | real, low, repo | D10-10 |
| 17 | scope | scope | low | not sent | D10-11 |
| 18 | scope | figure | low | not sent | D10-16 |
| 19 | scope | text | low | not sent | D10-17 |

The main catch (idx 0): the timed kernel stores the zero point in 8 bits, so the bytes ratio is
1.67 (not P33's 1.68 for a 4-bit zero point), and the 8-bit zero point was kept, not a dead end.
The measured 1.68x speed stands. All fixes are text, figure and repo changes; no run was needed.
