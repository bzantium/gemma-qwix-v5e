# One line a minute: time, host memory (MiB) and /dev/shm use, top 3 processes by RSS. Tests the
# host-OOM explanation for runtime losses; mirrored off the runtime every 90 s.
while true; do
  echo "$(date -u +%FT%TZ) $(free -m | awk '/Mem:/{print "used="$3" free="$4" avail="$7}') shm=$(du -sm /dev/shm 2>/dev/null | cut -f1) top=$(ps -eo rss,comm --sort=-rss | sed -n '2,4p' | awk '{printf "%s:%dM,", $2, $1/1024}')"
  sleep 60
done
