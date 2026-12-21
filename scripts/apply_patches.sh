#!/usr/bin/env bash
# Apply our changes to a FastFlowLM checkout (commit pinned in NOTICE.md).  Usage: scripts/apply_patches.sh /path/to/FastFlowLM
set -eu
LAB="$(cd "$(dirname "$0")/.." && pwd)"; FLM="${1:?path to a FastFlowLM checkout}"
D="$FLM/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu"; [ -d "$D" ] || { echo "not a FastFlowLM checkout: $D missing"; exit 1; }
( cd "$D" && patch -p1 --forward < "$LAB/patches/qwen4-moe-gpu.patch" )
cp "$LAB/engine/qwen4_moe_gpu.hpp" "$LAB/gpu/q4m_cuda_moe.h" "$D/"
echo "applied to $D"
