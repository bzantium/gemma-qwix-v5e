# results/

- `raw/<RUN_TAG>/`: what the benchmarks wrote, one JSON per workload with `_run` (settings) and
  `_meta` (provenance). Never edited by hand.
- `*.tsv`: tables built from raw by `analysis/summary.py`; each row's `source` names its file.
- `env.tsv`: provenance of every raw file.
