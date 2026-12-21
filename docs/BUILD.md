# Building and running Polymerase

Everything here was done on one machine (ASUS TUF A16, Ryzen AI 9 HX 370, RTX 4060 Laptop 8 GB, Fedora 44, CUDA 13.4, gcc 16, FastFlowLM 1.0.17). Other setups are untested; expect to adapt paths and flags.

## Prerequisites

- A working FastFlowLM 1.0.17 install (we use `~/.local/opt/flm-1.0.17`) and the model: `flm pull qwen4-lowmem:35b-a3b`. The model directory is expected at `~/.config/flm/models/Qwen4-35B-A3B-lowmem-NPU2`.
- XRT headers/libs in `/opt/xilinx/xrt` (used by `scripts/build_engine.sh`).
- git, curl, tar, patch, cmake, CUDA toolkit, a C++20 compiler with OpenMP and AVX512 support.
- Python 3 with the `tokenizers` package (only for `scripts/make_ids.py`).
- Free resources: the CUDA build takes about 6 minutes and uses all cores. Loading the model needs about 6 GB of extra RAM plus page cache, and about 7 GB of VRAM. Run `scripts/preflight.sh` first.

## 1. Fetch, patch, build

```
scripts/setup.sh --no-build    # fetch only: FastFlowLM at the pinned commit and llama.cpp at the pinned commit, into vendor/; patch applied to a COPY in build/flm-dev-kit
scripts/setup.sh               # same, then build the CUDA module and the patched engine library
```

Pins: FastFlowLM `b423263dee562b73f7cb2d128f50c90cce482461`, llama.cpp (ggml) `d106dbe71754139eb02cee17317ee915e8ffc0cd`. `vendor/` is never modified; the patch is applied to `build/flm-dev-kit` (a copy of upstream `flm-dev-kit`).

`scripts/build_engine.sh` links against `build/src/lib/xrt` (the prebuilt XRT helper libraries shipped inside the upstream FastFlowLM tree). setup.sh does not create that path; if it is missing, link it:

```
ln -s ../vendor/FastFlowLM/src build/src
```

The CUDA module is built by `gpu/CMakeLists.txt` (target `q4m_cuda_moe`, output `build/gpu/libq4m_cuda_moe.so`). `CMAKE_CUDA_ARCHITECTURES` is set to 89 (Ada); change it for another GPU generation.

Optional host harness (`q4m_run`, used by the A/B and quality scripts):

```
scripts/build_harness.sh 6
```

## 2. Private install copy

The patched engine library replaces `libqwen4_moe_npu.so` in a copy of the install, never in the original:

```
cp -a ~/.local/opt/flm-1.0.17 build/flm-private
cp build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/lib/libqwen4_moe_npu.so build/flm-private/lib64/
```

If your FastFlowLM install does not have `flm-run.sh` (a wrapper that sets up XRT paths), copy the environment from `scripts/q4m_npu_env.sh` instead.

## 3. Run

```
Q4M_GPU_LIB=$PWD/build/gpu/libq4m_cuda_moe.so Q4M_GPU_BATCH_MIN=512 Q4M_GPU_CACHE_MB=3000 Q4M_GPU_GDN=1 \
LD_LIBRARY_PATH=$PWD/build/gpu/ggml/src:$PWD/build/gpu/ggml/src/ggml-cuda \
  build/flm-private/flm-run.sh serve --port 52625 --ctx-len 32768
```

Or benchmark: `... flm-run.sh bench qwen4-lowmem:35b-a3b -c 8192 --bench-iterations 2`. Environment variables are listed in `README.md`. Without `Q4M_GPU_LIB` the build behaves like stock FastFlowLM. Only one process can use the NPU at a time.

A systemd user unit template is in `deploy/flm-serve-gpu.service`; edit its paths first.

## 4. Workloads for the quality checks

The original private workloads are not published. Generate neutral ones (needs a running server):

```
python3 scripts/gen_workloads_public.py --base http://127.0.0.1:52700   # writes traces/workloads/*.json
python3 scripts/make_ids.py                                             # writes traces/prompt_ids.json, traces/workloads_meta.json
```

`gen_workloads_public.py` writes the same layout `make_ids.py` and the check scripts read (`chat_it`, `code_edit`, `tool_json`, `reasoning`, `longctx_qa`; the `chat_it` key is kept for compatibility, its content is English). `make_ids.py` renders plain ChatML and needs `~/.config/flm/models/Qwen4-35B-A3B-lowmem-NPU2/tokenizer.json`. Because the prompts differ from the ones behind the published tables, results will differ slightly.

## 5. Checks and benchmarks

| Script | What it does |
|---|---|
| `scripts/run_e3b_check_npu.sh` | per workload: stock vs GPU path, ms/token, top-1 agreement, NLL (needs `build_harness.sh`, traces) |
| `scripts/run_e6_check_gdn.sh` | same with the GDN layer on the GPU |
| `scripts/run_e6_multiturn.sh` | multi-turn server test, GDN on/off, VRAM release in between |
| `scripts/bench_final.sh` | `flm bench` with GDN on and off |
| `scripts/ab_env.sh VAR [rounds]` | A/B one environment switch |
| `scripts/tune_decode.sh "VAR=1" ...` | decode micro-sweep over env variants |
| `scripts/sweep_upload.sh` | prefill upload path variants |
| `scripts/measure_memory.sh` | RAM/VRAM in four phases |
| `scripts/run_spec.sh` | DFlash2 speculative decoding experiment (needs the draft model in `models/dflash2`) |

Most scripts write into `measurements/` and `/tmp`. They default to the ports 52700-52702 for temporary servers.

## Troubleshooting

- `not a FastFlowLM checkout`: `apply_patches.sh` expects `flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu` under the given path.
- `patch` rejects hunks: your FastFlowLM is not at the pinned commit.
- Nothing changes in speed: check that `Q4M_GPU_LIB` is set and that the server log prints `q4m_gpu: init ok`.
- CUDA out of memory at init: another process holds VRAM; lower `Q4M_GPU_CACHE_MB`.
