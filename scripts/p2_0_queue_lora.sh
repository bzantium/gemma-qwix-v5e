#!/usr/bin/env bash
# P2-0 rerun of the LoRA rows after the closed-over-constants fix (see journal).
cd /content/q/code
export HF_HUB_CACHE=/content/q/hf JAX_COMPILATION_CACHE_DIR=/content/q/.jax_cache PYTHONUNBUFFERED=1
P=/content/q/venv/bin/python; D=/content/q/runs/p2_0
step() { local name=$1 lim=$2; shift 2; echo "== $(date -u +%T) $name"; timeout $lim "$@" > $D/$name.log 2>&1; local rc=$?; echo "== $(date -u +%T) $name rc=$rc"; }
step lora 900 $P -m q.p2_0 train --method lora --rank 16 --dir $D --batch 4 --steps 12
step lora_b8 900 $P -m q.p2_0 train --method lora --rank 16 --dir $D --batch 8 --steps 8
echo QUEUE_DONE
