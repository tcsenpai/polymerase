#!/usr/bin/env bash
# Memory cost of keeping the private patched FLM server resident (OpenAI-compatible endpoint): RAM (anon/pinned vs page cache), VRAM, in 4 phases.
# Phases: 1 server up, model not yet used | 2 right after a request | 3 idle past Q4M_GPU_IDLE_S (GPU released) | 4 after 60 s more idle.
# Output: measurements/E6/memory-idle.txt   Usage: scripts/measure_memory.sh [idle_s=20]
set -u
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"; mkdir -p measurements/E6; OUT=measurements/E6/memory-idle.txt; IDLE=${1:-20}; PORT=52702
: > $OUT
snap() {  # label
  local pid; pid=$(pgrep -f "flm.*serve.*--port $PORT" | head -1)
  echo "--- $1 ($(date +%T))" | tee -a $OUT
  if [ -n "$pid" ]; then
    awk '/^(Rss|Pss|Pss_Anon|Pss_File|Pss_Shmem|Locked):/ {printf "  %s %.2f GB\n", $1, $2/1048576}' /proc/$pid/smaps_rollup | tee -a $OUT
    grep -E "VmLck|VmPin" /proc/$pid/status | awk '{printf "  %s %.2f GB\n", $1, $2/1048576}' | tee -a $OUT
  fi
  free -m | awk 'NR==2 {printf "  system: used %.1f GB, buff/cache %.1f GB, available %.1f GB\n", $3/1024, $6/1024, $7/1024}' | tee -a $OUT
  echo "  VRAM used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a $OUT
}
Q4M_GPU_GDN=1 Q4M_GPU_LIB=$LAB/build/gpu/libq4m_cuda_moe.so Q4M_GPU_BATCH_MIN=512 Q4M_GPU_CACHE_MB=3000 Q4M_GPU_IDLE_S=$IDLE Q4M_GPU_HC=1 \
LD_LIBRARY_PATH=$LAB/build/gpu/ggml/src:$LAB/build/gpu/ggml/src/ggml-cuda \
  build/flm-private/flm-run.sh serve --host 127.0.0.1 --port $PORT --ctx-len 8192 > /tmp/mem_serve.log 2>&1 &
for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; sleep 2; done
sleep 3; snap "1 server up, no request yet"
curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen4-lowmem:35b-a3b","messages":[{"role":"user","content":"Name three facts about Paris."}],"temperature":0,"max_tokens":80}' > /tmp/mem_req.json
snap "2 right after a request (model loaded, GPU active)"
sleep $((IDLE + 12)); snap "3 idle > ${IDLE}s (GPU released)"
sleep 60; snap "4 idle +60 s"
grep -E "released|re-init|unload|keep" /tmp/mem_serve.log | cut -c1-160 | tee -a $OUT
pkill -f "flm.*serve.*--port $PORT"; sleep 4
echo "--- after stopping the server: $(free -m | awk 'NR==2 {printf "used %.1f GB, buff/cache %.1f GB", $3/1024, $6/1024}')" | tee -a $OUT
