#!/usr/bin/env bash
# Upload the committed code (q/, scripts/, tests/, or $PATHS; WIN=none skips the windows) and the Part 1 KL windows to a Colab runtime as one base64 tarball at
# /content/q/code.tgz over the proxy (Jupyter contents API). Needs COLAB_URL and COLAB_TOKEN
# (from .cache/colab.env; never commit them). Unpack on the runtime: mkdir -p /content/q/code &&
# tar xzf /content/q/code.tgz -C /content/q/code
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
# The Part 1 KL windows (made by q.chat_windows, not committed) come from the local run mirror.
WIN=${WIN:-.cache/runs_mirror/gqv5e-c3/p1/kl_windows/windows.npy}
mkdir -p "$tmp/x/data/kl_windows" && git archive --format=tar HEAD ${PATHS:-q scripts tests} | tar x -C "$tmp/x"
[ "${WIN}" = none ] || cp "$WIN" "$tmp/x/data/kl_windows/windows.npy"
tar czf "$tmp/code.tgz" -C "$tmp/x" .
python3 - "$tmp/code.tgz" > "$tmp/body.json" <<'PY'
import base64, json, sys
print(json.dumps({"type": "file", "format": "base64", "content": base64.b64encode(open(sys.argv[1], "rb").read()).decode()}))
PY
curl -sf -X PUT -H "X-Colab-Runtime-Proxy-Token: $COLAB_TOKEN" -H 'Content-Type: application/json' \
  --data-binary @"$tmp/body.json" "$COLAB_URL/api/contents/content/q/code.tgz" > /dev/null
echo "put code.tgz $(du -k "$tmp/code.tgz" | cut -f1) KB from $(git rev-parse --short HEAD)"
rm -rf "$tmp"
