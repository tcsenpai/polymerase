#!/usr/bin/env bash
# decode micro-sweep on the NPU harness (tool_json, 257 decode tokens): usage: tune_decode.sh "ENV=..." "ENV=..." ...  (each arg = one variant)
set -u
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"; . scripts/q4m_npu_env.sh
export LD_LIBRARY_PATH=$LAB/build/gpu/ggml/src:$LAB/build/gpu/ggml/src/ggml-cuda:$LD_LIBRARY_PATH
B=build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin/q4m_run; M=$HOME/.config/flm/models/Qwen4-35B-A3B-lowmem-NPU2
NAME=${NAME:-tool_json}; N=$(python3 -c "import json;print(json.load(open('traces/workloads_meta.json'))['$NAME']['n_resp'])")
for v in "$@"; do
  r=$(env $v Q4M_GPU_LIB=$LAB/build/gpu/libq4m_cuda_moe.so Q4M_GPU_VERBOSE=1 Q4M_GPU_BATCH_MIN=512 OMP_NUM_THREADS=12 nice -n 5 $B --npu $Q4M_XCLBIN/decode.xclbin --prefill $Q4M_XCLBIN/prefill_overlay.xclbin --logits --decode $N --chunk 4096 --max-len 8192 $M traces/prompt_ids.json /tmp/tune.txt $NAME 2>&1 | grep -E "decode of|decode lookups" | sed -E 's/.*after [0-9]+: //; s/q4m_gpu stats: decode lookups [0-9]+ hits [0-9]+ \(([0-9.]+%)\).*/hit \1/' | tr '\n' ' ')
  echo "$v :: $r"
done
