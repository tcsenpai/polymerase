#!/usr/bin/env bash
# Build the host-only Qwen4 harness (q4m_run) from build/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu with objects compiled in parallel.
# The Makefile target compiles all files in ONE single-threaded g++ call; this is the same command split per file.
# Usage: scripts/build_harness.sh [jobs=8]    Output: build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin/q4m_run
set -eu
J=${1:-8}
LAB="$(cd "$(dirname "$0")/.." && pwd)"
D="$LAB/build/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu"
cd "$D"
OUT="$LAB/build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu"; mkdir -p "$OUT/obj/speculate" "$OUT/bin"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -Wall -O3 -fopenmp -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -ffast-math -mavx512vnni -fmax-errors=1 \
 -I../../include -I../q4nx -I../../../aie2p-launchlib/launchlib/include -I/opt/xilinx/xrt/include -DDEBUG_LEVEL=0 -DVERBOSE=0"
SRCS="tools/q4m_run.cpp qwen4_moe_host.cpp qwen4_moe_forward.cpp qwen4_moe_decode.cpp qwen4_moe_prefill.cpp qwen4_moe_verify.cpp qwen4_moe_res16.cpp qwen4_moe_attn_npu.cpp qwen4_moe_pool.cpp speculate/dflash2_draft.cpp"
echo "compiler: $($CXX --version | head -1); jobs=$J"
t0=$(date +%s)
printf '%s\n' $SRCS | xargs -P "$J" -I{} sh -c "o=$OUT/obj/\$(echo {} | tr / _).o; echo compiling {}; $CXX $FLAGS -c {} -o \$o"
$CXX -fopenmp -o "$OUT/bin/q4m_run" $(for s in $SRCS; do echo "$OUT/obj/$(echo $s | tr / _).o"; done) \
  -L/opt/xilinx/xrt/lib -L../../../../src/lib/xrt -lxrt_coreutil ../../../../src/lib/xrt/libaiebu.a
echo "built $OUT/bin/q4m_run in $(( $(date +%s) - t0 )) s"
