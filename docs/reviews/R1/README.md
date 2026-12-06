# R1: repo review, Part 2, fix mode (2026-12-06)

Two reviewers: reproduce + code (fresh clone, README commands on CPU, tests), provenance + publish
(numbers to raw files, secret scan, history, licenses).

| # | sev | gap | action |
|---|---|---|---|
| 1 | high | p2_4_arms, p2_4_mmlu_pairs, p2_8_power stale after the Block-AP rerun files moved (bap rows from the first run); P2-8 low end 1.14 not 1.15; no post number affected | regenerated and committed; results.md P2-8 range fixed; `tests/test_p2_tsv_fresh.py` reruns the Part 2 scripts and diffs |
| 2 | high | Part 2 Reproduce block: one queue named (two ran), no QAT command, `cp` before `mkdir` | README now runs both queues with `mkdir -p`, says which raw folder each fills, and gives the QAT KL and MMLU commands (`scripts/p2_1_qat_mmlu_queue.txt` added from the run's queue) |
| 3 | high | D7 pairs quoted in the post (rotation alone 0.010; NVFP4-like; AWQ vs QAT) had no script or TSV | `scripts/analyze_p2_extra.py` writes `p2_4_extra.tsv`; results.md points to it (NVFP4-like MMLU interval now from the script: [-3.36, -0.52]; that sentence was cut from the post in F2) |
| 4 | high | history holds a home path (70eac7d: results/probe/p6*_gptq_awq.log) and a private project name (966ba1d: docs/brief.md, docs/journal.md, analysis/cover_ai.py); tree clean | added to the scheduled history scrub (journal); rerun `check_secrets.sh` and `git log --all -S` after it |
| 5 | medium | README never linked the Part 2 post; no Part 2 headline or figure | Part 2 subsection opens with the post link, a headline, a 4-row table and the rotation figure; References list both posts |
| 6 | medium | no _meta/git_sha in raw files; results/README.md described the template | results/README.md rewritten to what exists (queue, logs, journal rounds for commits) |
| 7 | medium | LICENSE placeholder; References miss C4, QAT checkpoint, 270M, GPTQ/AWQ reference code; ports unattributed | year filled; References added with licenses; attribution comments in `q/p2_7.py` |
| 8 | medium | leftovers: session glue with runtime paths, template placeholder in pyproject | glue moved to `scripts/session/` with a README; pyproject description filled; `run_all.sh`/`bench/example.py` kept as the template smoke test (`test_pipeline.py`) |
| 9 | medium | JAX tests error at collection without JAX; no test of the Part 2 pipeline | `tests/conftest.py` skips JAX test files when JAX is absent; freshness test added; 7 passed, 3 skipped on CPU without JAX |
| 10 | low | Part 2 failed runs scattered; docstring usage differs from README | "Failed and dead-end runs (Part 2)" in results.md; analyze_p2_1 docstring matches |

Left: raw JSONs carry no commit (documented, not retrofitted); queue run-log comments kept in the
queue files as they ran. One round: the high gaps were fixable without runs and are fixed.
