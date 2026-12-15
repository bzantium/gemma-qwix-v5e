#!/usr/bin/env bash
# Search history and working tree for secrets before making the repo public. Any hit needs a look.
# Writes .cache/secret-scan.txt ("commit <sha>" and hit counts, never the hits themselves): the
# phase-gate hook reads it to confirm the scan covered the commit being made public.
cd "$(dirname "$0")/.."
P='(token|secret|password|api_key)["'"'"' ]*[:=]|hf_[A-Za-z0-9]{20}|gh[pousr]_[A-Za-z0-9]{20}|AIza[0-9A-Za-z_-]{30}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20}|BEGIN [A-Z ]*PRIVATE KEY|"private_key"|client_email|eyJ[A-Za-z0-9_-]{10,}\.eyJ'
hist=$(git log -p --all -- . ':!scripts/check_secrets.sh' | grep -inE "$P")
tree=$(grep -rinE "$P" --exclude-dir=.git --exclude-dir=.venv --exclude-dir=.cache --exclude=check_secrets.sh .)
echo "== history (all branches)"; echo "${hist:-none}"
echo "== working tree"; echo "${tree:-none}"
if command -v gitleaks >/dev/null; then gitleaks git . && gitleaks dir .; fi
mkdir -p .cache
count() { [ -n "$1" ] && printf '%s\n' "$1" | wc -l || echo 0; }
printf 'commit %s\nhistory hits: %s\nworking tree hits: %s\n' \
  "$(git rev-parse HEAD)" "$(count "$hist")" "$(count "$tree")" > .cache/secret-scan.txt
