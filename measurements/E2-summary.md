# E2: GPU executor, standalone (measured 2026-12-21)

Harness `gpu/gpu_moe_harness.cpp` (ggml-cuda, llama.cpp master d106dbe7, CUDA 13.4, sm_89, gcc 16.2) reads expert blobs straight from model.q4nx (mmap).
Raw: `E2-check-tool_json.txt`, `E2-bench-T4096.txt`, `E2-decode-T1.txt`.

## Correctness (check): GPU vs CPU reference dump, T=192, all 40 layers, all 6 formats (iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s)
relative L2 error 1.4e-2 .. 3.0e-2 on every layer, 0 out of tolerance (5e-2). The residual is the different activation quantization
(ggml Q8_1 vs FLM Q8_K). No layer is off by orders of magnitude, so layout, format mapping and SwiGLU/weighting are right.
Final proof = top-1 agreement of whole-model logits (E3).

## Prefill ceiling (bench T=4096, synthetic uniform routing = all 256 experts touched, worst case)
- experts total 12.11 GB over 40 layers; GPU compute 730 ms (17.7 ms/layer; iq1_m layer 37 ms: no MMQ, fallback as predicted)
- upload from page cache (pageable memory, per-layer cudaMalloc + copy): 1368 ms = 8.9 GB/s (pinned staging should be faster)
- sequential 2099 ms => **1952 tok/s** of routed-expert work; ideal overlap 1368 ms => 2994 tok/s. Current whole system: ~270 tok/s.
- **GATE E2 (> 800 tok/s) PASSED** for the expert part. Not yet a whole-pipeline number.

## Decode (T=1, 16 layers resident = 4.32 GB, avg of 50)
0.094-0.124 ms per layer INCLUDING input upload, output download and sync => 1.77 ms for 16 layers, ~4.4 ms for 40 layers.
CPU today: ~29 ms/token for the routed experts (Q4M_HOST_PROF, host-only run).

## Amdahl (host-only profile, ms per decode token): moe 29, attn/gdn 23 (on NPU in the real system), mix ~10, ple 1-3 => experts ~45% of a token;
prefill 192-token pass: moe 1182 of 2418 ms (49%). Expected whole-system ceiling: decode ~ +35-50%, prefill ~ 1.5-2x. To be measured in E3/E4.
