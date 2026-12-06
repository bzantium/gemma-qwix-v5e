# Repo review R12 (Part 3, fix mode, 2026-12-07)

Mode: fix. Three lens subagents (reproduce from a fresh clone; provenance; code and publish
combined), Part 3 scope. Raw outputs: `reproduce.json`, `provenance.json`, `code_publish.json`
(home paths in them replaced by `<home>`). Each high and medium finding was verified by the session
while fixing it (the evidence reproduced: the failing `cp`, the skipped test, the home path in
history, the overwritten sheet), so no skeptic subagent ran this round.

| finding | kind | sev | fix | ledger |
|---|---|---|---|---|
| reproduce 3: `cp` into missing runs/p3_0; p3_5_run.sh cd; no P3-2 run lines | reproduce | high | `mkdir -p`; script cds to the repo root with `set -e`; `scripts/p3_2_commands.py` prints the step lines from the rows | R12-1 |
| code_publish 0: home path in D10 review JSON (tree and history, plus an older one from Part 1/2 history) | publish | high | tree fixed; history needs the owner's rewrite before going public | R12-2 |
| reproduce 0 / code_publish 1: test command skips or errors; XLA g128 branches untested | reproduce, code | medium | full `uv run` test line in README; new `test_xla_g128_paths_agree` over all four XLA_BEST variants (22 passed on CPU) | R12-3 |
| reproduce 1: cover_p3 overwrote Part 1's sheet.png | code | medium | writes `sheet-p3.png`; Part 1's `sheet.png` restored from e74dcf1 | R12-4 |
| reproduce 2: no Part 3 summary, figure, post link; What's here rows broken by a blank line | readme | medium | headline, figure, four-row table, post link, References; blank line removed | R12-5 |
| reproduce 4 / code_publish 2: known_issues.md template, pyproject and LICENSE placeholders | readme, publish | medium | known_issues.md gains a Part 3 section; LICENSE year and pyproject description are already fixed on main (Part 2's R1) and arrive with the rebase | R12-6 |
| code_publish 3 / provenance 3: P32 v2 has no run command; p32 files and p31/p34 unexplained; p3_5_summary docstring | provenance, code | medium/low | P32 run and summary lines in README; p32 files and p31/p34 explained; docstring path fixed | R12-7 |
| provenance 0: v0 "about 29.2" not printed; k_global missing | provenance | medium | results.md states the gap (29.0 without k_global, 29.2 with int8's time); post says "about 29" | R12-8 |
| provenance 1: results/README.md is the template | readme | medium | already rewritten on main (Part 2's R1); arrives with the rebase, then a Part 3 line | R12-9 |
| provenance 2: 77% rounds up | provenance | low | "76 to 77%" (results.md), "76%" (post) | R12-10 |
| provenance 4: raw `linear_GiB` misleading for XLA int4 | provenance | low | note in results.md P3-1 | R12-10 |
| code_publish 4: scripts crash on smaller data; hard-coded ratios in plots | code | low | plots_p3 skips missing formats and computes the title and alt ratios; analyze_p3_1 robustness and the unused zs in `prepare2` left as is (no effect on results) | R12-11 |

Round 2 not run: every high and medium finding was fixed or is waiting on the rebase or the owner's
history rewrite.
