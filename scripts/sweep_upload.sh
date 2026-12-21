#!/usr/bin/env bash
# A/B sweep of the prefill upload path in the real server stack (flm bench, 2 iterations each).  Output: measurements/E3/sweep-<tag>.txt
set -u
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"
export Q4M_GPU_LIB=$LAB/build/gpu/libq4m_cuda_moe.so Q4M_GPU_VERBOSE=1 Q4M_GPU_BATCH_MIN=${Q4M_GPU_BATCH_MIN:-512}
export LD_LIBRARY_PATH=$LAB/build/gpu/ggml/src:$LAB/build/gpu/ggml/src/ggml-cuda
run() { tag=$1; shift; echo "== $tag $(date +%T)"; env "$@" build/flm-private/flm-run.sh bench qwen4-lowmem:35b-a3b -c 8192 --bench-iterations 2 > measurements/E3/sweep-$tag.txt 2>&1; grep -E "^ +[0-9]+k \|" measurements/E3/sweep-$tag.txt; }
run pageable Q4M_GPU_PAGEABLE_UPLOAD=1
run pin-t1 Q4M_GPU_UPLOAD_THREADS=1
run pin-t2 Q4M_GPU_UPLOAD_THREADS=2
run pin-t4 Q4M_GPU_UPLOAD_THREADS=4
echo done
