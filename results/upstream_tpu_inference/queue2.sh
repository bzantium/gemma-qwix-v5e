#!/bin/bash
cd /content/w
P=venv/bin/python
export HF_HOME=/content/w/hf SKIP_JAX_PRECOMPILE=1 VLLM_LOGGING_LEVEL=INFO
while pgrep -f queue1.sh >/dev/null; do sleep 10; done
echo "== kernel tests (no cache env) $(date -u +%T)"
PYTHONPATH=/content/w/ov_ours timeout 900 $P -m pytest -q -p no:cacheprovider wna16_matmul_kernel_test.py 2>&1 | tail -4 > runs/test_kernel2.log
$P -c "from huggingface_hub import snapshot_download as s; s('RedHatAI/Qwen3-4B-quantized.w4a16')" > runs/dl.log 2>&1
echo "== e2e pr4056 $(date -u +%T)"
PYTHONPATH=/content/w/ov_pr4056 timeout 1500 $P e2e.py runs/e2e_pr4056.json > runs/e2e_pr4056.log 2>&1
echo "== e2e ours $(date -u +%T)"
PYTHONPATH=/content/w/ov_ours ENABLE_WNA16_MATMUL_KERNEL=1 timeout 1500 $P e2e.py runs/e2e_ours.json > runs/e2e_ours.log 2>&1
echo "== e2e ours flag off (main behaviour) $(date -u +%T)"
PYTHONPATH=/content/w/ov_ours timeout 600 $P e2e.py runs/e2e_main.json > runs/e2e_main.log 2>&1
echo "== done $(date -u +%T)"
