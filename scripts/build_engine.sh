#!/usr/bin/env bash
# Build the PATCHED engine library libqwen4_moe_npu.so (same flags as the engine Makefile, objects compiled in parallel).
# Output: build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/lib/libqwen4_moe_npu.so   (never installed anywhere by this script)
# Usage: scripts/build_engine.sh [jobs=8]
set -eu
J=${1:-8}
LAB="$(cd "$(dirname "$0")/.." && pwd)"
D="$LAB/build/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu"; cd "$D"
OUT="$LAB/build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu"; mkdir -p "$OUT/eobj" "$OUT/lib"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -fPIC -Wall -O3 -fopenmp -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -ffast-math -mavx512vnni -fmax-errors=1 \
 -I../../include -I../q4nx -I../../../aie2p-launchlib/launchlib/include -I/opt/xilinx/xrt/include -DDEBUG_LEVEL=0 -DVERBOSE=0"
LOCAL=$(ls *.cpp)
VIS=$(ls ../vision_common/*.cpp)
SPEC=$(ls speculate/*.cpp)
echo "compiler: $($CXX --version | head -1); jobs=$J; $(echo $LOCAL $VIS $SPEC | wc -w) sources"
t0=$(date +%s)
{ for s in $LOCAL; do echo "$s $OUT/eobj/$s.o"; done; for s in $VIS; do echo "$s $OUT/eobj/vision_$(basename $s).o"; done; for s in $SPEC; do echo "$s $OUT/eobj/spec_$(basename $s).o"; done; } \
 | xargs -P "$J" -L1 sh -c "echo compiling \$0; $CXX $FLAGS -c \$0 -o \$1"
OBJS=$(ls "$OUT"/eobj/*.o)
$CXX -shared $FLAGS -Wl,-Bsymbolic-functions -o "$OUT/lib/libqwen4_moe_npu.so" $OBJS \
  -L/opt/xilinx/xrt/lib -fopenmp -L../../../../src/lib/xrt -lxrt_coreutil ../../../../src/lib/xrt/libaiebu.a
echo "built $OUT/lib/libqwen4_moe_npu.so in $(( $(date +%s) - t0 )) s"
