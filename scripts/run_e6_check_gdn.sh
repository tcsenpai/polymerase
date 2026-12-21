#!/usr/bin/env bash
# E3b correctness + speed per workload on the REAL decode path (NPU products via --npu): baseline (CPU experts) vs full GPU path.
# Output: measurements/E3/check-npu-gdn.txt  (per workload: ms/token both ways, top-1 agreement, NLL).  Logits in /tmp/npu_{base,gpu}_<name>.txt
set -u
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"
. scripts/q4m_npu_env.sh
BIN=build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin/q4m_run
MODEL=$HOME/.config/flm/models/Qwen4-35B-A3B-lowmem-NPU2
export OMP_NUM_THREADS=12
G_LD=$LAB/build/gpu/ggml/src:$LAB/build/gpu/ggml/src/ggml-cuda
for name in ${@:-tool_json chat_it code_edit reasoning longctx_qa}; do
  n=$(python3 -c "import json;print(json.load(open('traces/workloads_meta.json'))['$name']['n_resp'])")
  echo "== $name decode=$n $(date +%T)"
  for mode in base gpu; do
    if [ $mode = gpu ]; then E="Q4M_GPU_GDN=1 Q4M_GPU_HC=1 Q4M_GPU_LIB=$LAB/build/gpu/libq4m_cuda_moe.so Q4M_GPU_BATCH_MIN=512 LD_LIBRARY_PATH=$G_LD:$LD_LIBRARY_PATH"; else E="X=1"; fi
    env $E nice -n 5 "$BIN" --npu "$Q4M_XCLBIN/decode.xclbin" --prefill "$Q4M_XCLBIN/prefill_overlay.xclbin" --logits --decode "$n" --chunk 4096 --max-len 8192 \
        "$MODEL" traces/prompt_ids.json "/tmp/npu_${mode}_$name.txt" "$name" 2>&1 | grep -E "prefill of|decode of" | sed "s/^/  [$mode] /"
  done
  python3 scripts/compare_logits.py "/tmp/npu_base_$name.txt" "/tmp/npu_gpu_$name.txt" | head -2
  cp "/tmp/npu_base_$name.txt" "/tmp/logits_$name.txt.npubase"; ln -sf "/tmp/npu_gpu_$name.txt" "/tmp/gpu_logits_$name.txt"; ln -sf "/tmp/npu_base_$name.txt" "/tmp/logits_$name.txt"
  python3 scripts/nll_compare.py "$name"
done
echo "done $(date +%T)"
