# Host-RAM guard: every 5 s, if MemAvailable < 3 GiB, kill the training/vLLM processes before the
# kernel OOM killer (or Colab) takes the whole VM, and log it. Also, every minute, log the biggest
# python process's RSS split (anon / file / shmem) so the host-memory breakdown is recorded.
LOG=/content/q/runs/hostguard.log
n=0
while true; do
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$avail" -lt 3072 ]; then
    echo "$(date -u +%FT%TZ) KILL avail=${avail}MiB" >> $LOG
    ps -eo pid,rss,cmd --sort=-rss | head -5 >> $LOG
    pkill -9 -f "q\.(exp_|serve|p2_)"
    sleep 30
  fi
  if [ $((n % 12)) -eq 0 ]; then
    pid=$(ps -eo pid,rss,comm --sort=-rss | awk '$3 ~ /python|VLLM/ {print $1; exit}')
    [ -n "$pid" ] && echo "$(date -u +%FT%TZ) avail=${avail}MiB pid=$pid $(grep -E 'VmRSS|RssAnon|RssFile|RssShmem' /proc/$pid/status | awk '{printf "%s%dM ", $1, $2/1024}') shm=$(du -sm /dev/shm | cut -f1)M" >> $LOG
  fi
  n=$((n+1)); sleep 5
done
