#!/usr/bin/env bash
# Reproducible setup from nothing: fetch the two pinned upstreams, apply our patch, build the CUDA module and the patched engine library.
# Usage: [JOBS=6] [CUDA_ARCH=89] scripts/setup.sh [--no-build]     (--no-build: fetch + patch only; the CUDA build takes ~6 min and a lot of CPU)
# Needs: git, curl, tar, patch, cmake, CUDA toolkit + a C++20 compiler (we used CUDA 13.4 / gcc 16 / Fedora 44), an installed FastFlowLM (>= 1.0.17).
set -eu
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"
FLM_URL=https://github.com/ROCm/FastFlowLM; FLM_PIN=b423263dee562b73f7cb2d128f50c90cce482461
GGML_PIN=d106dbe71754139eb02cee17317ee915e8ffc0cd
mkdir -p vendor build
echo "note: the FastFlowLM checkout is ~1.6 GB (mostly src/ with kernels and libs); the first fetch takes a while"
if [ ! -d vendor/FastFlowLM/.git ]; then
  git init -q vendor/FastFlowLM && git -C vendor/FastFlowLM remote add origin "$FLM_URL"
  git -C vendor/FastFlowLM fetch -q --depth 1 origin "$FLM_PIN" && git -C vendor/FastFlowLM checkout -q FETCH_HEAD
fi
[ "$(git -C vendor/FastFlowLM rev-parse HEAD)" = "$FLM_PIN" ] || { echo "FastFlowLM is not at the pinned commit $FLM_PIN"; exit 1; }
if [ ! -d vendor/llama.cpp ]; then
  curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$GGML_PIN" | tar xz -C vendor && mv vendor/llama.cpp-"$GGML_PIN" vendor/llama.cpp
fi
if [ ! -d build/flm-dev-kit ]; then cp -r vendor/FastFlowLM/flm-dev-kit build/flm-dev-kit; scripts/apply_patches.sh build; fi   # patch the COPY, never the pristine checkout
ln -sfn "$LAB/vendor/FastFlowLM/src" build/src   # build_engine.sh links against ../../../../src/lib/xrt relative to the engine dir
echo "fetched + patched: FastFlowLM $FLM_PIN, ggml $GGML_PIN"
[ "${1:-}" = "--no-build" ] && exit 0
# nvcc is usually not on PATH (Fedora/NVIDIA installers put it in /usr/local/cuda/bin): find it, or fail early with a clear message
if ! command -v nvcc >/dev/null 2>&1; then
  for d in "${CUDA_HOME:-}" /usr/local/cuda /opt/cuda; do [ -x "$d/bin/nvcc" ] && { export PATH="$d/bin:$PATH"; break; }; done
fi
command -v nvcc >/dev/null 2>&1 || { echo "error: nvcc not found. Install the CUDA toolkit or set CUDA_HOME=/path/to/cuda"; exit 1; }
cmake -S gpu -B build/gpu -DCMAKE_BUILD_TYPE=Release ${CUDA_ARCH:+-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH} || { echo "error: cmake configure failed"; exit 1; }
cmake --build build/gpu --target q4m_cuda_moe -j"${JOBS:-6}" || { echo "error: CUDA module build failed"; exit 1; }
[ -s build/gpu/libq4m_cuda_moe.so ] || { echo "error: build/gpu/libq4m_cuda_moe.so was not produced"; exit 1; }
scripts/build_engine.sh "${JOBS:-6}"
echo "built. Next: docs/BUILD.md (private install copy + running)."
