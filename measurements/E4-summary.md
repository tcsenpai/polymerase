# E4: GPU takes the dense decode products too, lifecycle, final numbers (measured 2026-12-21)

Profile that drove it (q4m_run --npu, per decode token, tool_json): hc 10.2 ms, in_proj 19.8, out_proj 7.1, moe 35.9, lm_head 9.7 (NPU products are bandwidth-bound at ~40-60 GB/s;
the GPU reads at ~250 GB/s). After moving routed experts (E3) moe was still 23.5 ms, mostly the NPU shared expert + host-blocking GPU calls.

## What was added after E3 (patch 0003 + gpu/q4m_cuda_moe.cpp)
1. **Shared expert on the GPU**, fused in the same ggml graph as the routed experts (Q8_0 weights repacked from the engine's 32x256 tile layout to ggml block_q8_0 at init, 122 MB).
2. **Async promotion thread** (own CUDA stream, pinned staging, `ready` flag per slot): misses are copied into the LRU cache off the critical path (host-blocking promotions were 7 ms/token).
3. **Pinned I/O** per layer: a D2H into pageable memory is synchronous and serialised the GPU part with the CPU misses (launch cost 0.2 -> 0.077 ms/call).
4. **Dense Q8_0 GEMVs on the GPU**: in_proj (stacked parts), out_proj, lm_head (81 matrices, ~2.0 GB VRAM). Decode cache shrinks 4.7 -> 3.1 GB (hit rate ~79-89%, still fine).
5. **Cache warm-up from prefill statistics**: implemented, gave +1% hit rate and cost ~2.8 s of prefill: OFF by default (`Q4M_GPU_WARM=1`).
6. **Pinned multi-thread upload for prefill**: faster in the isolated harness (17.7 -> 11.3 s for 5.9k tokens) but SLOWER in the real stack (extra CPU threads steal time from the host-side prefill):
   sweep (`scripts/sweep_upload.sh`, prefill tok/s at 1k/2k/4k/8k): pageable 666/835/722/569, pinned-1thread 561/801/592/516, pinned-2 609/825/675/545, pinned-4 549/790/665/509. Default = pageable (`Q4M_GPU_PINNED_UPLOAD=1` to opt in). Lesson: benchmark in the real stack, not in isolation.
7. **Lifecycle** (author rule: heavy models must not hold VRAM when unused): idle release after 120 s (`Q4M_GPU_IDLE_S`), NPU/CPU path serves meanwhile, lazy re-init on the next request, full shutdown from the engine destructor.
   Verified on a private server: VRAM 6148 MiB -> 374 MiB after idle -> 6148 MiB after two more requests; identical text in all three requests; decode 6.7 (cold) -> 17.6 (re-init in progress) -> 28.9 tok/s.

## Final numbers, real stack (`flm bench -c 8192 --bench-iterations 3`, private install, flm-serve stopped)
| context | prefill tok/s base -> now | decode tok/s base -> now |
|---|---|---|
| 1k | 277 -> 661 (2.4x) | 13.2 -> 27.2 (2.1x) |
| 2k | 291 -> 811 (2.8x) | 13.3 -> 25.8 (1.9x) |
| 4k | 274 -> 692 (2.5x) | 13.1 -> 25.5 (1.9x) |
| 8k | 246 -> 556 (2.3x) | 12.6 -> 19.8 (first iteration cold, ~24 warm) |
Per-workload decode in the NPU harness (CPU experts vs full GPU path): tool_json 80.0 -> 40.1 ms/token, chat_it 81.5 -> 37.1, code_edit 83.0 -> 39.9, reasoning 83.1 -> 44.6, longctx_qa (5.2k ctx) 90.2 -> 50.2.

## Quality on the real decode path (teacher-forced, `scripts/run_e3b_check_npu.sh`, NPU+CPU baseline vs full GPU path)
top-1 agreement 96.8% (3640/3761): tool_json 97.3, chat_it 93.6, code_edit 98.3, reasoning 97.1, longctx_qa 97.7.
NLL of the true next token, delta GPU-base (nats/token): -0.0066, +0.0185, +0.0024, -0.0015, -0.0106. For reference the NPU path itself differs from the host-only path by 3.5% top-1 flips.
Italian chat is the least stable workload (+0.018 nats): watch it in real use.

## Where the decode time goes now (host profile, ms/token, steady state, 41 ms total)
attn/gdn host core 11.5, hc mixers ~11 (host mix + NPU hc products), routed+shared experts path 10.8, dense GPU GEMVs ~10 (121 GPU round trips per token, ~0.08-0.1 ms latency each), PLE 0.7.

## Tuning that did NOT pay (measured, noise is about +-2 ms/token, CPU at 95 C so thermals add noise)
- CUDA spin-wait on sync (`Q4M_GPU_SPIN=1`): 40.8/43.7 vs 42.5/41.8 ms/token -> no effect (off).
- Promotions per layer per token 1/2/4: 38.0/40.7/37.7 ms on chat_it -> within noise (kept 2).
- Decode cache size (dense weights use ~2 GB of the 7.8 GB): chat_it 2200 MB 42.8, 3000 MB 40.7, 3600 MB 37.6 ms (hit 84/89/91%); longctx_qa (5.2k context, two orders)
  3000 MB 46.9/46.7, 3600 MB 48.2/44.7, 4200 MB 50.5/51.5 -> more than ~3.6 GB does not help and 4.2 GB hurts (VRAM pressure with the prefill working set). Default stays 3000 MB (3600 is a possible small gain).
Raw: `E4-tune-spin.txt`, `E4-tune-cache*.txt`; script `scripts/tune_decode.sh`.

## Attention/delta-net core on the GPU: investigated, NOT done (my estimate was wrong)
I estimated the host attn/gdn core at 11.5 of 41 ms per token. A per-part profile (`Q4M_HOST_PROF=2`, decode, ms/token) shows the real math is small:
gd_delta 2.5-2.7, gd_conv 0.25, gd_silu_l2 0.07, gd_gate 0.06, at_core 0.45-0.6, at_idxk 0.12, at_rope 0.02 => ~3.5 ms (9%). The other ~8 ms I had counted there are the host waiting on MY GPU dense calls
(gd_in 4.3, gd_out 1.9, at_in 1.1, at_out 0.6). A GPU port could save <= 3 ms and each extra launch costs ~0.08 ms: not worth it. The biggest single items per token are hc_mm 10.2 ms (81 tiny NPU products, latency-bound),
the expert path ~10.8 ms and the ~121 GPU round trips (~8 ms): decode is now limited by ~250 serial sync hops per token, not by compute.

## Next levers chosen with the author (B + C)
B. Speculative decoding (DFlash 2 draft, 0.4 GB): AMD reports 2.7x mean on qwen4 (chat 1.56x, code 1.87x, math 3.3-3.7x; step ~127 ms vs ~68 ms plain on the NPU-experts package) because it amortises the fixed per-layer latency over several tokens.
C. Fuse the hc / dense hops to cut synchronisations (est. -3..-5 ms/token).
