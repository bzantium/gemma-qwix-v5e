#!/usr/bin/env bash
# Wait for the P2-1 server to exit, then score Google's QAT checkpoint on the KL windows against the
# base model's reference (one 12B on the host at a time).
set -e
while pgrep -f "q.serve --out /content/q/runs/p2_1 " > /dev/null; do sleep 10; done
echo "$(date -u +%T) p2_1 server gone, starting qat kl"
O=/content/q/runs/p2_1_qatkl
mkdir -p $O/kl
cp -r /content/q/runs/p2_1/kl_windows $O/ && rm -f $O/kl_windows/RELOAD
cp /content/q/runs/p2_1/kl/ref.npz /content/q/runs/p2_1/kl/ref.json $O/kl/
cp /content/q/code2/scripts/p2_1_qat_kl_queue.txt $O/queue.txt
cd /content/q/code2
export MALLOC_ARENA_MAX=2 HF_HUB_CACHE=/content/q/hf JAX_COMPILATION_CACHE_DIR=/content/q/.jax_cache PYTHONUNBUFFERED=1
exec /content/q/venv/bin/python -m q.serve --out $O --tasks kl \
  --repo google/gemma-4-12B-it-qat-q4_0-unquantized --queue $O/queue.txt > $O/serve.log 2>&1
