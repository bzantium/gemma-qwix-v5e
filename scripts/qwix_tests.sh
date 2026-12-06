#!/usr/bin/env bash
# qwix's gptq_core test file at the fork branch (bzantium/qwix fix-gptq-bf16), on the runtime host.
cd /content/q && ([ -d qwix-fork ] || git clone -q -b fix-gptq-bf16 https://github.com/bzantium/qwix.git qwix-fork)
cd qwix-fork && git pull -q
UV_SYSTEM_PYTHON=false uv pip install -q --python /content/q/venv/bin/python pytest absl-py
JAX_PLATFORMS=cpu PYTHONPATH=$PWD timeout 1800 /content/q/venv/bin/python -m pytest -q tests/contrib/gptq_core_test.py 2>&1 | tail -20
echo QWIX_TESTS_DONE
