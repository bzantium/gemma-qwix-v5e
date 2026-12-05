#!/usr/bin/env bash
# Search history and working tree for secrets before making the repo public. Any hit needs a look.
cd "$(dirname "$0")/.."
P='(token|secret|password|api_key)["'"'"' ]*[:=]|hf_[A-Za-z0-9]{20}|gh[pousr]_[A-Za-z0-9]{20}|AIza[0-9A-Za-z_-]{30}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20}|BEGIN [A-Z ]*PRIVATE KEY|"private_key"|client_email|eyJ[A-Za-z0-9_-]{10,}\.eyJ'
echo "== history (all branches)"; git log -p --all -- . ':!scripts/check_secrets.sh' | grep -inE "$P" || echo "none"
echo "== working tree"; grep -rinE "$P" --exclude-dir=.git --exclude-dir=.venv --exclude-dir=.cache --exclude=check_secrets.sh . || echo "none"
if command -v gitleaks >/dev/null; then gitleaks git . && gitleaks dir .; fi
