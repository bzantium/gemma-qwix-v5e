# Draft review D11 (Part 3, 2026-12-07, round 2 after the D10 fixes)

Two lens subagents (facts; craft and scope combined) with every P8, E9 and D10 ledger line as
`known`. Raw outputs: `facts.json`, `craft_scope.json`. The two medium findings were checked by the
session directly against docs/results.md instead of a skeptic subagent (both confirmed: the batch 8
ratio is 1.47x, below the bytes ratio, and the batch-1 XLA per-channel number is unpadded); lows
were not sent.

| file / idx | kind | severity | verdict | ledger |
|---|---|---|---|---|
| facts 0 | text | medium | real: TL;DR tied 1.47x at batch 8 to the bytes ratio | D11-1 |
| facts 1 | text | low | real: "costs nothing" for the 8-bit zero point | D11-2 |
| facts 2 | text | low | real: projection for the final kernel is 1.10x, not 1.12x | D11-3 |
| craft_scope 0 | scope | medium | real: blocks section six numbers, unpadded batch-1 number | D11-4 |
| craft_scope 1 | text | low | real: benchmark caveat said three times | D11-5 |
| craft_scope 2 | text | low | real: method note after the results, not in the setup | D11-6 |
| craft_scope 3 | figure | low | real: cover message "half the bytes" not drawn | D11-7 |

Fresh reader 1 (docs/reviews/F11/reader1.md) ran on the same draft; its fixes are listed in the
ledger as F11-*.
