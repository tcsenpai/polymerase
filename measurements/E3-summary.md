# E3/E4: GPU executor inside the real engine (measured 2026-12-21)

What: `libqwen4_moe_npu.so` rebuilt from the patched copy (patches 0001-0003) + `libq4m_cuda_moe.so` (ggml-cuda, `gpu/`), loaded with dlopen via `Q4M_GPU_LIB`.
Runs in a PRIVATE install copy (`build/flm-private`, original `~/.local/opt/flm-1.0.17` untouched; backup of the original engine lib in `backups/`).
Same benchmark as E0 (`flm bench qwen4-lowmem:35b-a3b -c 8192 --bench-iterations 2`), flm-serve stopped, `Q4M_GPU_BATCH_MIN=512`, decode cache 4.5 GB.
Raw: `measurements/E3/bench-gpu-1.txt`, `check-logits.txt`, `nll-compare.txt`.

## Speed (real system: NPU + CPU + GPU)
| context | prefill tok/s base -> GPU | x | TTFT base -> GPU (s) | decode tok/s base -> GPU |
|---|---|---|---|---|
| 1k | 277 -> 726 | 2.6 | 3.6 -> 1.4 | 13.2 -> 15.5 (+17%) |
| 2k | 291 -> 861 | 3.0 | 6.7 -> 2.3 | 13.3 -> 15.4 (+16%) |
| 4k | 274 -> 759 | 2.8 | 14.2 -> 5.1 | 13.1 -> 14.6 (+12%) |
| 8k | 246 -> 550 | 2.2 | 31.9 -> 15.1 (+-3.9) | 12.6 -> 13.8 (+10%) |
Decode cache hit rate during the bench: 91.5% (bench text is repetitive: real workloads 83-91%, see E1). 1.17M prefill token-layers went through the GPU batch path.

## Correctness (host-only harness, teacher-forced, same token ids, CPU path vs GPU path)
| workload | decode tokens | top-1 agreement | median |dlogprob| | NLL cpu -> gpu (nats/token) |
|---|---|---|---|---|
| tool_json | 257 | 98.8% | 0.0001 | 0.2652 -> 0.2612 |
| chat_it (Italian) | 699 | 95.0% | 0.0108 | 0.5267 -> 0.4980 |
| code_edit | 700 | 98.0% | 0.0001 | 0.1978 -> 0.1976 |
| reasoning | 1405 | 96.6% | 0.0031 | 0.2594 -> 0.2643 |
| longctx_qa | 700 | 98.3% | 0.0005 | 0.2592 -> 0.2533 |
Overall top-1 agreement 3649/3761 = 97.0%. The true-next-token NLL is the same within +-0.03 nats/token (mostly slightly LOWER on GPU): no quality loss; the ~3% top-1 flips are
near-ties caused by different activation rounding (ggml Q8_1 vs FLM Q8_K, ~2% relative error per MoE layer, E2). Greedy generations will diverge in wording earlier than 200 tokens, not in quality.

## Why decode gains only +10-17%
Routed experts were ~45% of a decode token (E2 amdahl). They now cost ~4-5 ms on the GPU + the CPU for the ~9-13% misses, but attention/GDN, mixing, PLE, lm_head and the NPU
shared-expert phases are unchanged. Remaining ideas: overlap more of the NPU work with the GPU part, avoid the CPU batch function for the few misses (use the decode pool), warm the cache from prefill statistics.

## Not done / caveats
- The original flm-serve (:52625) is untouched and still stopped, as found. Ready-made but NOT installed: `deploy/flm-serve-gpu.service`.
- VRAM: ~5.7 GB in use while the model is loaded (cache 4.7 GB + staging 0.66 GB + workspace); no other CUDA workload at the same time.
- Prefill of long prompts is bound by the pageable-memory upload (8.9 GB/s) and by the 4096 chunking; pinned staging could add more. 8k run has high variance.
- Quality check is teacher-forced on 5 workloads (3.7k tokens); no end-to-end task benchmark.
