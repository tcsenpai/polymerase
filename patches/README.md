# patches/

`qwen4-moe-gpu.patch` modifies four files of FastFlowLM's Qwen4 MoE engine (`flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu/`):
`qwen4_moe_decode.cpp`, `qwen4_moe_forward.cpp`, `qwen4_moe_npu.cpp`, `qwen4_moe_prefill.cpp`.
It is a unified diff against upstream commit `b423263dee562b73f7cb2d128f50c90cce482461` (ROCm/FastFlowLM).

**License.** The diff contains upstream context lines, which are FastFlowLM's code, MIT, Copyright (c) 2026 Advanced Micro Devices, Inc. (text in `../NOTICE.md`).
The lines we add are CC0-1.0 like the rest of this repo. Anything you build from the patched tree is subject to the MIT terms for the upstream parts.
Some upstream files carry an AMD "All rights reserved" header; the FastFlowLM README states the whole code base, including `flm-dev-kit/`, is MIT. Upstream has no root LICENSE file (checked 2026-12-21), the grant is in its README and `THIRD_PARTY_NOTICES.txt`.

**Apply** (needs a FastFlowLM checkout at the pinned commit): `scripts/apply_patches.sh /path/to/FastFlowLM`. It also copies `engine/qwen4_moe_gpu.hpp` and `gpu/q4m_cuda_moe.h` next to the engine sources.
Regenerate after changing the engine: `scripts/make_patches.sh` (lab tree only).

**What it does** (all of it is inactive unless `Q4M_GPU_LIB` points to the CUDA module; any GPU failure falls back to the stock CPU/NPU path):
- `eval_host_moe_batch` hook (prefill, batch >= `Q4M_GPU_BATCH_MIN`): routed experts streamed through the GPU.
- Decode hook: hot experts resident in VRAM (LRU), cold ones on the CPU; shared expert, in/out projections, lm_head, hyper-connection mixers as GPU GEMVs.
- GDN layers (`Q4M_GPU_GDN=1`): whole decode layer in one GPU graph, delta state and conv ring resident in VRAM, synced to the host before anything on the host reads it.
- `ple_table::prefetch` before the n-gram row gather (`Q4M_PLE_PREFETCH=0` disables).
- Engine destructor calls `q4m_gpu_shutdown()` to release the VRAM.
