#!/usr/bin/env bash
# Mirror $REMOTE_DIR from the Colab runtime into .cache/runs_mirror/<runtime id>/ over the
# proxy (Jupyter contents API), skipping checkpoints and files that did not change in size.
# usage: REMOTE_DIR=content/<proj>/runs colab_pull.sh [loop_seconds]   (with a value, repeats forever)
# Reads COLAB_RUNTIME, COLAB_URL, COLAB_TOKEN from .cache/colab.env (gitignored; refresh it from get_runtime).
cd "${REPO:-$PWD}"; export REMOTE_DIR=${REMOTE_DIR:-content/rl/runs}
while true; do
  . .cache/colab.env
  RID=${COLAB_RUNTIME##*/}; OUT=.cache/runs_mirror/$RID; mkdir -p "$OUT"
  python3 - "$OUT" <<'PY'
import json, os, sys, urllib.request
out = sys.argv[1]; url = os.environ.get("COLAB_URL") or open(".cache/colab.env").read().split("COLAB_URL=")[1].split()[0]
tok = open(".cache/colab.env").read().split("COLAB_TOKEN=")[1].split()[0]
def get(path, raw=False):
    u = f"{url}/files/{path}" if raw else f"{url}/api/contents/{path}?content=1"
    req = urllib.request.Request(u, headers={"X-Colab-Runtime-Proxy-Token": tok})
    return urllib.request.urlopen(req, timeout=60).read()
def walk(path):
    for it in json.loads(get(path))["content"]:
        p = it["path"]
        if it["type"] == "directory":
            if os.path.basename(p) in ("ckpt", "tb", "wandb"): continue
            walk(p)
        else:
            dst = os.path.join(out, os.path.relpath(p, os.environ.get("REMOTE_DIR", "content/rl/runs")))
            size = it.get("size")
            if size is None or size > 200 * 2**20: continue
            if os.path.exists(dst) and os.path.getsize(dst) == size: continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(get(p, raw=True))
try:
    walk(os.environ.get("REMOTE_DIR", "content/rl/runs")); print("pulled", out, flush=True)
except Exception as e:
    print("pull failed:", type(e).__name__, str(e)[:200], flush=True)
PY
  [ -z "$1" ] && break
  sleep "$1"
done
