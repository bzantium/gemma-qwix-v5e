#!/bin/bash
cd /content/w
P=venv/bin/python
mkdir -p runs
echo "== boot $(date -u +%T)"; bash bootstrap.sh > runs/boot.log 2>&1; tail -1 runs/boot.log
echo "== kernel tests $(date -u +%T)"
PYTHONPATH=/content/w/ov_ours timeout 600 $P -m pytest -q -p no:cacheprovider wna16_matmul_kernel_test.py 2>&1 | tail -3 > runs/test_kernel.log; cat runs/test_kernel.log
echo "== bench $(date -u +%T)"
PYTHONPATH=/content/w/ov_ours BENCH_DEFAULT_TILES=1 BENCH_SKIP_XLA=1 BENCH_MS=1,8,128 timeout 900 $P bench.py runs/bench.jsonl > runs/bench.log 2>&1
echo "== e2e $(date -u +%T)"
HF_HOME=/content/w/hf SKIP_JAX_PRECOMPILE=1 PYTHONPATH=/content/w/ov_ours ENABLE_WNA16_MATMUL_KERNEL=1 timeout 600 $P e2e.py runs/e2e_ours.json > runs/e2e_ours.log 2>&1
grep ^speed runs/e2e_ours.log
echo "== done $(date -u +%T)"
