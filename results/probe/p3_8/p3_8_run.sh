# P3-8: tokamax gmm_v2 (tpu-inference PR #4056's v5e int4 g128 W4A16 path) vs our w4mm kernel and
# int8 per channel, whole-model decode on one v5e, same harness as P3-1 (p3_1_decode.py).
# On a fresh runtime after bootstrap_runtime.sh (venv, Tunix 29989b5) with the code at /content/q/code:
#   nohup setsid bash /content/q/code/results/probe/p3_8/p3_8_run.sh > /content/q/runs/p3_8.log 2>&1 &
set -ex
cd /content/q/code
P=/content/q/venv/bin/python
export UV_SYSTEM_PYTHON=false UV_CACHE_DIR=/content/q/.uvcache HF_HUB_CACHE=/content/q/hf
uv pip install --python $P "jax[tpu]==0.11.2" "jaxlib==0.11.2" "tokamax==0.0.18.dev20261116"
$P -c "import importlib.metadata as m; [print(k, m.version(k)) for k in ['jax','jaxlib','libtpu','flax','qwix','google-tunix','tokamax']]"
mkdir -p /content/q/runs/p3_8
uv pip freeze --python $P > /content/q/runs/p3_8/freeze.txt
$P results/probe/p3_8_gmm_check.py /content/q/runs/p3_8
$P results/probe/p3_1_decode.py /content/q/runs/p3_8 int8pc,k128,gmm,gmmz
echo P3_8_DONE
