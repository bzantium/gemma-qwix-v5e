#!/usr/bin/env bash
# Wait for the QAT MMLU server to exit, then start the P2-1 server (one 12B on the host at a time).
while pgrep -f "q.serve --out /content/q/runs/p2_1_qat" > /dev/null; do sleep 10; done
echo "$(date -u +%T) qat server gone, starting p2_1"
cd /content/q/code2
export MALLOC_ARENA_MAX=2 HF_HUB_CACHE=/content/q/hf JAX_COMPILATION_CACHE_DIR=/content/q/.jax_cache PYTHONUNBUFFERED=1
exec /content/q/venv/bin/python -m q.serve --out /content/q/runs/p2_1 --tasks kl,mmlu \
  --mmlu data/mmlu_pro_2500.json --calib /content/q/runs/c4_calib/windows.npy \
  --queue /content/q/runs/p2_1/p2_1_queue.txt > /content/q/runs/p2_1/serve.log 2>&1
