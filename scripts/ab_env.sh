#!/usr/bin/env bash
# Generic A/B of one env switch on the real NPU decode path (GPU dense+hc on). Alternates VAR=0 / VAR=1, N rounds.
# Usage: scripts/ab_env.sh VAR [rounds=3] [workload=chat_it] [ntok=300]
set -u
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"; . scripts/q4m_npu_env.sh
export OMP_NUM_THREADS=12; G=$LAB/build/gpu; V=$1
for r in $(seq 1 ${2:-3}); do for on in 0 1; do
  echo -n "round $r $V=$on: "
  env $V=$on Q4M_GPU_LIB=$G/libq4m_cuda_moe.so Q4M_GPU_BATCH_MIN=512 Q4M_GPU_HC=1 LD_LIBRARY_PATH=$G/ggml/src:$G/ggml/src/ggml-cuda:$LD_LIBRARY_PATH \
   nice -n 5 build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin/q4m_run --npu $Q4M_XCLBIN/decode.xclbin --prefill $Q4M_XCLBIN/prefill_overlay.xclbin --logits --decode ${4:-300} --chunk 4096 --max-len 8192 \
   $HOME/.config/flm/models/Qwen4-35B-A3B-lowmem-NPU2 traces/prompt_ids.json /tmp/abe_x.txt ${3:-chat_it} 2>&1 | grep -E "decode of" | sed 's/.*after [0-9]*: //'
done; done
