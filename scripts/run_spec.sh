#!/usr/bin/env bash
# E5: DFlash2 speculative decode on the real NPU path (verify of 8 positions runs on the host MoE path:
# --verify xclbin needs NPU-resident experts, the lowmem model keeps them on the host).
# Per workload: CPU verify (nogpu) vs GPU verify (gpu, Q4M_GPU_BATCH_MIN=$BM so 8-row batches use the GPU).
# Usage: [NNEW=128] [BM=8] run_spec.sh [workloads...]   (default chat_it code_edit reasoning)
# NOTE: --spec N is the number of tokens to GENERATE, not the block width (the block is fixed at 8 by the draft).
set -u
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"
. scripts/q4m_npu_env.sh
BIN=build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin/q4m_run
MODEL=$HOME/.config/flm/models/Qwen4-35B-A3B-lowmem-NPU2
export OMP_NUM_THREADS=12
G=$LAB/build/gpu
for name in ${@:-chat_it code_edit reasoning}; do
  for mode in nogpu gpu; do
    if [ $mode = gpu ]; then
      E="Q4M_GPU_LIB=$G/libq4m_cuda_moe.so Q4M_GPU_BATCH_MIN=${BM:-8} Q4M_GPU_HC=1 LD_LIBRARY_PATH=$G/ggml/src:$G/ggml/src/ggml-cuda:$LD_LIBRARY_PATH"
    else
      E="X=1"
    fi
    echo "== $name $mode $(date +%T)"
    env $E nice -n 5 "$BIN" --npu "$Q4M_XCLBIN/decode.xclbin" --prefill "$Q4M_XCLBIN/prefill_overlay.xclbin" \
      --spec "${NNEW:-128}" --draft models/dflash2 --chunk 4096 --max-len 8192 \
      "$MODEL" traces/prompt_only_ids.json /dev/null "$name" 2>&1 \
      | grep -E "spec wall|spec after|per cycle|accepted drafts|q4m_run:|rror" | cut -c1-260
  done
done
echo "done $(date +%T)"
