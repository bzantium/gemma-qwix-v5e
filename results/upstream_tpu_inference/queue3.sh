#!/bin/bash
cd /content/w
while pgrep -f queue2.sh >/dev/null; do sleep 10; done
echo "== bench2 $(date -u +%T)"
PYTHONPATH=/content/w/ov_ours BENCH_SHAPES=gate_up,down,g12b_up,g12b_down BENCH_MS=1,8,128 timeout 1500 venv/bin/python bench2.py runs/bench2.jsonl > runs/bench2.log 2>&1
echo "== done $(date -u +%T)"
