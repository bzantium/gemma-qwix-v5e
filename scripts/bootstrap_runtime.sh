# Rebuild everything on a fresh Colab v5e-1 runtime in one step (idempotent): folders, host
# monitor, venv (jax[tpu], qwix 0.1.10, Tunix main 29989b5), and the 12B checkpoint in the HF cache.
# Upload first (scripts/colab_put.sh with DEST=content/q/probe): p0_install.sh, hostmon.sh, this file.
#   nohup setsid bash /content/q/probe/bootstrap_runtime.sh > /content/q/runs/bootstrap.log 2>&1 &
set -x
mkdir -p /content/q/probe /content/q/runs /content/q/hf /content/q/.jax_cache /content/q/bench
cd /content/q
pgrep -f hostguard.sh > /dev/null || nohup setsid bash /content/q/probe/hostguard.sh > /dev/null 2>&1 &
pgrep -f hostmon.sh > /dev/null || nohup setsid bash /content/q/probe/hostmon.sh > /content/q/runs/hostmon.log 2>&1 &
[ -x venv/bin/python ] || bash /content/q/probe/p0_install.sh > /content/q/runs/p0_install.log 2>&1
venv/bin/python -c "import jax, qwix, tunix; print('ok', jax.__version__, qwix.__version__, jax.devices())"
if [ -n "${DL_12B:-}" ]; then
  HF_HUB_CACHE=/content/q/hf venv/bin/python -c "import huggingface_hub as h; h.snapshot_download('google/gemma-4-12B-it', max_workers=16, allow_patterns=['*.json','*.safetensors','tokenizer*'])"
fi
echo bootstrap_done > /content/q/runs/BOOTSTRAP_DONE
