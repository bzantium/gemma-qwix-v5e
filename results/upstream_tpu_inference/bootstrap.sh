#!/bin/bash
# Build the venv and two tpu_inference overlays (ours, PR #4056) on a v5e-1.
set -euxo pipefail
W=/content/w
cd $W
export UV_SYSTEM_PYTHON=false
command -v uv || pip install -q uv
[ -d venv ] || uv venv -p 3.12 venv
uv pip install --python venv/bin/python vllm-tpu==0.34.0 pytest pytest-mock absl-py 2>&1 | tail -3
SITE=$(venv/bin/python -c 'import importlib.util,os;print(os.path.dirname(importlib.util.find_spec("tpu_inference").origin))')
echo "SITE=$SITE"
for ov in ours pr4056; do
  rm -rf ov_$ov; mkdir -p ov_$ov; cp -r $SITE ov_$ov/tpu_inference
  (cd ov_$ov && patch -p1 --no-backup-if-mismatch < $W/$ov.patch)
done
venv/bin/python -c 'import jax; print(jax.__version__, jax.devices())'
echo BOOTSTRAP_DONE
