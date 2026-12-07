#!/bin/bash
cd /content/w
export PYTHONPATH=/content/w/ov_ours JAX_COMPILATION_CACHE_DIR=/content/w/jaxcache
P=venv/bin/python
mkdir -p runs
echo "== kernel tests $(date -u +%T)"
timeout 900 $P -m pytest -q -p no:cacheprovider wna16_matmul_kernel_test.py 2>&1 | tail -15 > runs/test_kernel.log
echo "== layer tests $(date -u +%T)"
timeout 900 $P -m pytest -q -p no:cacheprovider test_wna16.py 2>&1 | tail -30 > runs/test_layer.log
echo "== bench $(date -u +%T)"
rm -f runs/bench.jsonl
timeout 2400 $P bench.py runs/bench.jsonl > runs/bench.log 2>&1
echo "== done $(date -u +%T)"
