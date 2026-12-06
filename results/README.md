# results/

- `raw/<RUN_TAG>/`: what the runtime wrote, never edited by hand. Each Part 2 run folder holds the
  queue it ran (`queue.txt`), the server log (`serve*.log`) and per-config JSON/NPZ files under
  `kl/`, `mmlu/` and per-study folders (`h6rot/`, `bapdiag/`). The JSONs record the config, the
  windows and library versions; they carry no git commit. Which commit and runtime session produced
  each folder is in `docs/journal.md` (the Round named in `docs/results.md` for that section).
- `p1/`, `p2/`: TSV tables built from raw by `scripts/analyze_p1.py` and `scripts/analyze_p2_*.py`
  (commands in the README); `tests/test_p2_tsv_fresh.py` checks the Part 2 TSVs match what the
  scripts write now.
- `probe/`: small CPU and T0 probes from before the main runs.
