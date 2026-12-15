# Experiments review E9 (Part 3, 2026-12-07, after P3-0..P3-7 and the runtime release)

The Workflow tool was not available, so the three lens prompts of `workflows/review.js` for stage
"experiments" (method, repro, scope) ran as independent subagents with every ledger line as
`known`; skeptic subagents then checked the high and medium findings, one batch per kind
(experiment: idx 0, 1, 2, 5, 6; scope: 9, 10, 11). Raw lens outputs: `method.json`, `repro.json`,
`scope.json`; merged list `all.json` (idx used below); skeptic verdicts `verdicts.json`.

| idx | lens | kind | lens severity | skeptic | ledger |
|---|---|---|---|---|---|
| 0 | method | experiment | high | real, medium, body (text fix suffices) | E9-3 |
| 1 | method | experiment | high | real, high, body (text fix suffices) | E9-1 |
| 2 | method | experiment | medium | real, medium, repo (text fix suffices) | E9-4 |
| 3 | method | text | low | not sent | E9-7 |
| 4 | repro | text | medium | not sent: same as idx 3, already fixed | E9-7 |
| 5 | repro | experiment | medium | real, medium, repo (text fix suffices) | E9-5 |
| 6 | repro | experiment | medium | real, medium, repo (text fix suffices) | E9-6 |
| 7 | repro | text | low | not sent | E9-8 |
| 8 | repro | code | low | not sent | E9-9 |
| 9 | scope | scope | high | real, high, body | E9-2 |
| 10 | scope | scope | medium | real, medium, repo | E9-10 |
| 11 | scope | scope | medium | refuted (repo table; body plan already trimmed) | E9-11 |
| 12 | scope | scope | low | not sent | E9-12 |
| 13 | scope | scope | low | not sent | E9-13 |

idx 0 and 9 name the same problem from two kinds (the journey's step numbers are microbenchmark
sums); idx 3 and 4 are the same sentence. Every confirmed experiment gap was judged closable by an
honest text fix (caveat, narrowing, or CPU arithmetic from raw data), so no new run enters the plan
and no runtime is requested. The optional reruns (full-model v0 / s1 steps, padded int4 per channel
at batch 1, a decode-path agreement check, retimed 8k rows) are listed in the ledger as declined
with reasons; the owner can ask for them at Gate B (about 1.9 h TPU, about 6.5 units, within the cap).
All fixes landed the same day in docs/results.md, docs/brief.md (structure note), docs/plan.md,
docs/notes.md, results/probe/p3_7_summary.py and results/probe/p3_1_decode.py.
