#!/usr/bin/env bash
# Upload local files to a Colab runtime over its proxy, into /${DEST:-content/rl/probe}/ (the folder must exist).
# Needs COLAB_URL and COLAB_TOKEN in the environment (from the Colab MCP get_runtime); never commit them.
set -euo pipefail
for f in "$@"; do
  python3 - "$f" <<'PY' | curl -sf -X PUT -H "X-Colab-Runtime-Proxy-Token: $COLAB_TOKEN" -H 'Content-Type: application/json' --data-binary @- "$COLAB_URL/api/contents/${DEST:-content/rl/probe}/$(basename "$f")" >/dev/null && echo "put $f"
import json, sys
print(json.dumps({"type": "file", "format": "text", "content": open(sys.argv[1]).read()}))
PY
done
