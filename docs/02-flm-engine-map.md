# 02 FLM engine map (what matters for us)

Upstream: FastFlowLM (ROCm/FastFlowLM, MIT runtime + free binary kernels), shallow clone in `vendor/FastFlowLM`,
commit `b423263dee562b73f7cb2d128f50c90cce482461` (2026-12-21). Installed runtime: FLM **1.0.17** in `~/.local/opt/flm-1.0.17` (since 2026-12-21; was 1.0.16, kept in `~/.local/opt/flm-1.0.16`;
service launcher `flm-run.sh`). Engine libs are prebuilt `lib/libqwen4_moe_npu.so` (check which version dir holds the one we patch). Paths below are relative to `vendor/FastFlowLM/`.

## Architecture in one paragraph
`flm` (CLI + OpenAI/Ollama server) loads one engine `.so` per model family. An engine implements `causal_lm`
(`src/include/causal_lm.hpp`: forward, prefill, KV get, checkpoint/restore, optional speculate) and is driven by an
`AutoModel` (tokenizer, chat template, sampler). NPU kernels are prebuilt `.xclbin` files; weights are `model.q4nx`.
A stable C ABI for external backends exists in `src/include/AutoModel/model_extension.h` (not needed for our plan).
Single NPU, global mutex, max 16 xclbins per device, ~2.2 ms per hw_context switch.

## Dense reference: Llama engine (`flm-dev-kit/FLM_DLL/detail/llama_npu`, 2.1k lines)
Decode = ONE fused `layer.xclbin` per layer, queued as a host runlist, then lm_head. KV import/export via
`flm_state_api` (`kv_rows_read/write`, bf16 "striped" layout). Useful as a readable model of the pattern.

## Target engine: Qwen4-35B-A3B (`flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu`, ~24.8k lines)
Constants (`qwen4_moe_host.hpp`): D=2048, NL=40 (layer i is full attention iff i%4==3, others gated delta net),
**NE=256 experts, TOPK=8, FF=512**, shared expert SFF=512, VOCAB=248320, indexer-based sparse attention.
Two packages share the engine:
- `qwen4:35b-a3b` experts Q4_K on the NPU (22.2 GB pinned, does not fit here)
- `qwen4-lowmem:35b-a3b` (**ours**): routed experts stay in `model.q4nx` as **ggml IQ1_M..IQ3_S blocks, mmapped zero-copy
  and computed on CPU with AVX-512 VNNI** (`qwen4_moe_vnni.hpp`, `qwen4_moe_iq_vnni.hpp`); NPU does attention/GDN/shared
  expert/lm_head (4 GB pinned); a 21.8 GB n-gram embedding table is read from `Qwen4-35B-A3B-engram-Q8_0.gguf_file`.

### The seam (this is where a GPU executor plugs in)
`struct LayerHostMoe` (`qwen4_moe_vnni.hpp:869`): per-layer non-owning pointers `up_raw/gate_raw/down_raw` into the mmap,
formats `up_fmt/gate_fmt/down_fmt` (`MoeWeightFmt`, 7 ggml IQ types, same block sizes as ggml: IQ3_XXS 98 B/256, IQ1_M 56 B/256...),
`*_row_bytes`, `*_exp_bytes` (stride per expert).
Router runs on the HOST (`route(L, x, T, top, topw)` in `qwen4_moe_forward.cpp ~2241`) so top-k is already in host memory.
Then:
- **Prefill / batch:** `vnni::eval_host_moe_batch(routed, x, top, topw, L.host_moe, T, D, FF, NE, TOPK)`
  (`qwen4_moe_forward.cpp:2263`, `qwen4_moe_prefill.cpp:1245`). In: x[T][D] f32, top[T][8], topw[T][8]. Out: routed[T][D].
- **Decode (T=1):** `vnni::eval_host_moe_single_range(out, xq, top_ids, top_w, L.host_moe, D, FF, k0, k1)`
  (`qwen4_moe_decode.cpp:1240-1254`), already called on *ranges of the 8 selected experts* (0..4, 4..8) from two thread groups.
  => splitting a token's 8 experts between CPU and GPU is structurally natural.
- Shared expert (`sh_gate/sh_up/sh_down`) and the final combine (`o = sgate*shared + routed`) stay as they are.
Everything crosses the seam as plain host float arrays: a CUDA executor can be a separate `.so` (dlopen) with the same signature,
falling back to CPU. No `causal_lm` change => no vtable/ABI rebuild of other engines (see warning in `causal_lm.hpp`).

### Existing instrumentation (free)
Env vars read by the engine: `Q4M_ROUTE_STATS` (prints distinct experts per layer for 8-token passes), `Q4M_TRACE`/`Q4M_TRACE_DIR`,
`Q4M_HOST_PROF` (host profiler laps incl. `moe_route`), `Q4M_NPU_CHECK` (compare NPU vs reference), `Q4M_ATTN_HEADS`, `Q4M_SPARSE_Q`.
`speculate/dflash2_draft.*` = in-NPU speculative draft (separate package `qwen4-dflash2`).
`tools/q4m_run.cpp` = standalone runner (candidate for building a test harness without the server).

## Sizes (derived, not measured)
- one expert (gate+up+down) ~ 3*512*2048 weights at ~3.25 bpw ~ **1.2-1.5 MB**; 15.7 GB / (256*40) = 1.53 MB.
- decode reads 8 experts * 40 layers ~ **~0.5 GB/token** from RAM/page cache (14 tok/s => ~7 GB/s effective).
- 5 GB VRAM budget ~ 32% of all expert slots (~3300 of 10240; ~82 per layer).
- prefill chunk (max_prefill_len 4096): x in f32 = 32 MB per layer each way; 40 layers => ~2.6 GB round trip ~0.1 s at 25 GB/s.
- prefill touches ~all 256 experts per layer => streaming the full 15.7 GB per chunk: 0.6 s from pinned RAM at 25 GB/s, 2-5 s from NVMe.
- prefill FLOPs: 2*3*512*2048*8 ~ 50 MFLOP/token/layer => ~2 GFLOP/token => 4096 tok ~ 8 TFLOP per chunk.

## Build facts
- Engines build from `flm-dev-kit/FLM_DLL` (`bash build_<model>.sh`, CMake, XRT headers in /opt/xilinx/xrt/include present).
  Upstream tests with g++-13/Ubuntu; this box has gcc 16.2 (Fedora 44): unverified. AVX-512 + BF16 + VNNI present on the CPU.
- CUDA 13.4 at /usr/local/cuda (nvcc not in PATH), driver 595.91, compute 8.9. Boost-devel 1.90 present.
