#!/usr/bin/env bash
# P2-0 on a v5e-1 runtime, after bootstrap (venv, 12B in the HF cache) and code at /content/q/code.
#   nohup setsid bash /content/q/code/scripts/p2_0_queue.sh > /content/q/runs/p2_0/queue.log 2>&1 &
# Each step is its own process with a hard time limit, so a hang cannot stall the queue.
cd /content/q/code
export HF_HUB_CACHE=/content/q/hf JAX_COMPILATION_CACHE_DIR=/content/q/.jax_cache PYTHONUNBUFFERED=1
P=/content/q/venv/bin/python; D=/content/q/runs/p2_0; mkdir -p $D
step() { local name=$1 lim=$2; shift 2; echo "== $(date -u +%T) $name"; timeout $lim "$@" > $D/$name.log 2>&1; local rc=$?; echo "== $(date -u +%T) $name rc=$rc"; }
[ -f $D/slice.pkl ] || step prep 2400 $P -m q.p2_0 prep --dir $D --windows data/kl_windows/windows.npy --n 16
step gptq 1800 $P -m q.p2_0 gptq --dir $D
step blockap 1200 $P -m q.p2_0 train --method blockap --dir $D --batch 4 --steps 12
step lora 1200 $P -m q.p2_0 train --method lora --rank 16 --dir $D --batch 4 --steps 12
step blockap_b8 1200 $P -m q.p2_0 train --method blockap --dir $D --batch 8 --steps 8
echo QUEUE_DONE
