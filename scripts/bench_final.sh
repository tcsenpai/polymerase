#!/usr/bin/env bash
# Real-stack bench (flm bench on the PRIVATE patched build): GDN on GPU off/on, everything else as the deploy unit. Output: measurements/E6/bench-gdn{0,1}.txt
set -u
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"; mkdir -p measurements/E6
for gdn in 1 0; do
  echo "== GDN=$gdn $(date +%T)"
  Q4M_GPU_GDN=$gdn Q4M_GPU_LIB=$LAB/build/gpu/libq4m_cuda_moe.so Q4M_GPU_BATCH_MIN=512 Q4M_GPU_CACHE_MB=3000 Q4M_GPU_HC=1 \
  LD_LIBRARY_PATH=$LAB/build/gpu/ggml/src:$LAB/build/gpu/ggml/src/ggml-cuda \
  build/flm-private/flm-run.sh bench qwen4-lowmem:35b-a3b -c 8192 --bench-iterations 2 > measurements/E6/bench-gdn$gdn.txt 2>&1
  grep -E "^ +[0-9]+k \|" measurements/E6/bench-gdn$gdn.txt
done
echo "done $(date +%T)"
