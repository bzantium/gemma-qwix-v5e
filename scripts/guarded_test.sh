#!/usr/bin/env bash
# Run a command on the runtime host next to a 12B server, killing it if host MemAvailable drops
# under ${MIN_MB:-6000} MB, so memory pressure lands on the side job, never on the server.
# Usage: scripts/guarded_test.sh <log> <cmd> [args...]
log=$1; shift
"$@" > "$log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$a" -lt "${MIN_MB:-6000}" ]; then
    pkill -9 -P $pid; kill -9 $pid; echo "guard: killed at MemAvailable ${a} MB" >> "$log"; exit 99
  fi
  sleep 1
done
wait $pid; rc=$?; echo "rc=$rc" >> "$log"; exit $rc
