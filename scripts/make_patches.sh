#!/usr/bin/env bash
# Regenerate patches/ + engine/ from the pristine upstream engine (vendor/FastFlowLM, pinned commit) and our modified copy (build/flm-dev-kit).
# patches/qwen4-moe-gpu.patch : unified diff of the 4 upstream files we modify (apply with -p1 from FLM_DLL/detail/qwen4_moe_npu)
# engine/*.hpp                : the new files we add to that directory
set -eu
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"
A=vendor/FastFlowLM/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu; B=build/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu
rm -f patches/*.patch
( cd "$LAB" && for f in qwen4_moe_decode.cpp qwen4_moe_forward.cpp qwen4_moe_npu.cpp qwen4_moe_prefill.cpp; do
    diff -u --label "a/$f" --label "b/$f" "$A/$f" "$B/$f" || true; done ) > patches/qwen4-moe-gpu.patch
cp "$B/qwen4_moe_gpu.hpp" engine/qwen4_moe_gpu.hpp
cmp -s gpu/q4m_cuda_moe.h "$B/q4m_cuda_moe.h" || echo "note: gpu/q4m_cuda_moe.h differs from the engine copy (the engine only needs the layer struct)"
echo "upstream pin: $(git -C vendor/FastFlowLM log -1 --format=%H)"; wc -l patches/qwen4-moe-gpu.patch
