# P0: one Python 3.12 venv on a Colab TPU v5e-1 with jax[tpu], flax, qwix (PyPI) and Tunix main at a
# fixed commit (the Gemma 4 NNX model and its safetensors loader). Run on the runtime:
#   bash /content/q/probe/p0_install.sh > /content/q/runs/p0_install.log 2>&1
set -x
mkdir -p /content/q/runs /content/q/hf /content/q/.jax_cache
cd /content/q
command -v uv > /dev/null || pip install -q uv
export UV_SYSTEM_PYTHON=false UV_CACHE_DIR=/content/q/.uvcache
[ -x venv/bin/python ] || uv venv -p 3.12 venv
P=/content/q/venv/bin/python
uv pip install --python $P "jax[tpu]" "qwix==0.1.10" \
  "git+https://github.com/google/tunix@29989b59f9cfa77b4108dbd7cf6af189b56e07fe" transformers huggingface_hub pyarrow psutil
$P -c "import importlib.metadata as m; [print(k, m.version(k)) for k in ['jax','jaxlib','libtpu','flax','qwix','google-tunix','transformers']]"
$P -c "import jax; print(jax.devices())"
uv pip freeze --python $P > /content/q/runs/p0_freeze.txt
