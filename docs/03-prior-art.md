# 03 Prior art

| work | what it does | what we take / why it differs |
|---|---|---|
| FastFlowLM `qwen4-lowmem` | NPU (attn, GDN, shared expert) + CPU VNNI experts mmapped from SSD + disk n-gram table | Our baseline. Already tiered; no GPU. |
| HeteroLLM / HeteroInfer (arXiv 2501.14794) | Mobile SoC GPU+NPU: layer-level and tensor-level (row/seq/hybrid cut) partition; decode split to use total DRAM bandwidth; fast sync | Source of the idea that decode benefits from adding bandwidth. Works because GPU and NPU share DRAM and have custom sync. Ours: dGPU on PCIe, so split on *experts*, not rows. |
| tierstream / strix-stream (hyukudan/tierstream) | Weight cache VRAM / pinned RAM / NVMe for MoE+dense on CUDA/HIP; address table, LRU (95-98% hit on DeepSeek traces), host read-ahead, lookahead router prediction | Closest design to our tier manager; C ABI `ts.h`. Their finding: streaming pays for MoE decode with hot set, prefill, and capacity; NOT dense decode. Candidate to reuse instead of writing our own. |
| Project Maya / saguaro (ksanislo) | Per-family MoE engines streaming experts VRAM/RAM/SSD, DSpark/MTP drafting | Evidence the approach works at 200B+ on big GPUs; engines are model-specific. |
| MiniMaxBrain (MMB) | llama.cpp/GGML runtime paging MoE experts from SSD into bounded RAM cache | Paging policy ideas. |
| "Greg-Knee" MiniMax-M2.7 GGUF | llama.cpp `-ot` regex placing expert layers on GPU/RAM/NVMe via a MIP | What stock llama.cpp can do today: static layer placement. Good fallback baseline (E-ref). |
| llama.cpp `--n-cpu-moe` / `-ot ...=CPU` | Experts on CPU, attention on GPU | Reference baseline for "GPU+CPU+RAM" MoE on this box. |
| llm.npu, ShadowNPU | NPU-centric prefill with CPU/GPU fallback | Context for NPU prefill limits. |
| Splitwise / DistServe | Disaggregated prefill/decode | Rationale for GPU-prefill (compute-bound) vs NPU-decode (bandwidth-bound). |
| FLM `oga-hipep` backend + auto-route | AMD's own NPU+GPU (HIP) parallel scheduling | Proves the multi-device pattern inside FLM; HIP only, not CUDA. |

## Why our angle is different
Stock stacks move weights to the compute (RAM -> PCIe -> GPU). Here the NPU/CPU compute where the weights already are
(RAM at ~120 GB/s vs PCIe ~25 GB/s) and the GPU is added as a third executor: hot experts resident in VRAM for decode,
bulk expert streaming for prefill. The router already lives on the host, so no extra sync design is needed.
