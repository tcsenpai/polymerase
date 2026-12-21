#!/usr/bin/env bash
# Read-only preflight before any NPU/GPU/model measurement. Exit 0 = safe to proceed, 1 = not safe.
# Usage: scripts/preflight.sh [min_avail_gb]   (default 14)
MIN=${1:-14}
fail=0
avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
avail_gb=$(awk -v k="$avail_kb" 'BEGIN{printf "%.1f", k/1048576}')
echo "MemAvailable: ${avail_gb} GB (need >= ${MIN})"
awk -v a="$avail_gb" -v m="$MIN" 'BEGIN{exit !(a+0 >= m+0)}' || { echo "  FAIL: not enough free RAM"; fail=1; }
echo "Top RSS:"; ps -eo rss,comm --sort=-rss | head -6 | awk '{printf "  %6.1f GB  %s\n",$1/1048576,$2}' | tail -5
echo "VRAM:"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | sed 's/^/  /'
echo "flm-serve: $(systemctl --user is-active flm-serve 2>/dev/null)"
ps_json=$(curl -s -m 3 localhost:52625/api/ps 2>/dev/null)
echo "flm loaded models: $(echo "$ps_json" | python3 -c 'import sys,json
try:
    d=json.load(sys.stdin); print([m["name"] for m in d.get("models",[])] or "none")
except Exception: print("server unreachable")')"
echo "NPU device: $(ls /dev/accel/ 2>/dev/null | tr '\n' ' ')"
echo "Load avg: $(cut -d' ' -f1-3 /proc/loadavg)"
echo "Disk /home free: $(df -h /home | awk 'NR==2{print $4}')"
[ $fail -eq 0 ] && echo "PREFLIGHT OK" || echo "PREFLIGHT BLOCKED"
exit $fail
