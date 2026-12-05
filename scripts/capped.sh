#!/usr/bin/env bash
# Run a local command under a hard 2 GB memory cap (WSL host; a broad run once reached 5 GB).
# Refuses to start when MemAvailable is under 2500 MB. Usage: scripts/capped.sh <cmd> [args...]
set -euo pipefail
avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
if (( avail < 2500 )); then echo "capped.sh: MemAvailable ${avail} MB < 2500, not starting" >&2; exit 3; fi
exec systemd-run --user --scope --quiet -p MemoryMax=${CAP:-2G} -p MemorySwapMax=0 -- "$@"
