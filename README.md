# Polymerase

**Run a 35B mixture-of-experts model at 35 tokens/s on one laptop, by making the NPU, the GPU and the CPU work on it together.**

Polymerase is a small CUDA module plus a patch for [FastFlowLM](https://github.com/ROCm/FastFlowLM). FastFlowLM runs Qwen4-35B-A3B on an AMD Ryzen AI NPU and leaves the expensive part (the routed experts) to the CPU. We move the parts a GPU is good at onto an NVIDIA card, and keep the NPU for what it does well.

| | Stock FastFlowLM | With Polymerase | |
|---|---|---|---|
| Decode (1k context) | 13.2 tok/s | **35.4 tok/s** | 2.7x |
| Prefill (2k context) | 291 tok/s | **827 tok/s** | 2.8x |
| Quality vs stock | | top-1 agreement 92-98%, NLL change within +-0.011 nats/token | within noise in our tests |

Measured on an ASUS TUF A16 (Ryzen AI 9 HX 370, RTX 4060 Laptop 8 GB) with `flm bench` on the real server stack. Details, 4k/8k numbers and caveats are below.

**Unofficial.** Not affiliated with, endorsed by or sponsored by AMD, FastFlowLM, Alibaba/Qwen or the ggml authors. Built on FastFlowLM (MIT, Copyright (c) 2026 Advanced Micro Devices, Inc.). Powered by FastFlowLM.

## Will it work on my machine?

It is built for one model, but not for one exact computer. What it needs, and what we have actually tested:

| Your setup | Expected | Status |
|---|---|---|
| Ryzen AI (XDNA2) laptop + NVIDIA RTX 40xx with 8 GB, Linux | the full result above | **Tested** (our machine) |
| Same, RTX 30xx or 50xx with 8 GB or more | should work: the CUDA code is plain ggml-cuda, set `CUDA_ARCH` (86 for RTX 30xx, 120 for RTX 50xx) | Not tested |
| Same, more VRAM (12-24 GB) | may be faster: raise `Q4M_GPU_CACHE_MB` so more experts stay resident. In our tuning a bigger cache helped chat and hurt long-context, so tune it for your workload | Not tested |
| Same, 6 GB VRAM | may fit with a smaller `Q4M_GPU_CACHE_MB`, slower | Not tested |
| Ryzen AI desktop or mini PC (XDNA2) + discrete NVIDIA GPU | should work, same code path | Not tested |
| More RAM or a faster SSD | helps: the model and a 21.7 GB table are memory-mapped | Not tested, follows from the design |
| No NPU, NVIDIA GPU + CPU only | prefill gains (the GPU executor does not need the NPU); lower decode gains. Only through the `q4m_run` harness, not packaged as a server | Partly tested (harness) |
| AMD or Intel GPU, Apple silicon | no, the executor is CUDA only (ggml also has HIP and Vulkan backends, so a port is plausible) | Not supported |
| Windows | not supported by these scripts | Not supported |
| A different model | no: layer counts, expert layout and tensor formats are specific to Qwen4-35B-A3B "lowmem" | Not supported |

If you try it on something we did not, please open an issue with your numbers, good or bad. That is the most useful thing you can send.

## What it is

Upstream FastFlowLM already runs the Qwen4-35B-A3B "lowmem" package with attention and dense layers on the XDNA2 NPU and the routed experts on the CPU, reading expert weights from an mmapped file. Two things are slow there: prefill (CPU memory-bandwidth bound) and decode (the CPU walks 8 routed experts per layer per token).

We add a CUDA module that takes over the parts a laptop GPU is good at, using the ggml CUDA kernels directly on the expert blocks stored in the model file:

- `gpu/q4m_cuda_moe.cpp` (about 1300 lines) and its C API `gpu/q4m_cuda_moe.h`. Loaded at run time with `dlopen` when `Q4M_GPU_LIB` is set.
- `patches/qwen4-moe-gpu.patch` (308 lines), a diff against FastFlowLM commit `b423263dee562b73f7cb2d128f50c90cce482461`.
- `engine/qwen4_moe_gpu.hpp`, the glue between the engine and the module.
- ggml (llama.cpp commit `d106dbe71754139eb02cee17317ee915e8ffc0cd`) is used unmodified.

If `Q4M_GPU_LIB` is unset, or the GPU fails to initialise, the engine runs the stock NPU/CPU path.

## Results

Measured with `flm bench` on the patched build (the real server stack), RTX 4060 Laptop 8 GB, context 8192. "Stock" is FastFlowLM 1.0.17 `qwen4-lowmem` without our patch.

| Context | Stock decode tok/s | Ours decode tok/s | Stock prefill tok/s | Ours prefill tok/s |
|---|---|---|---|---|
| 1k | 13.2 | 35.4 | 277 | 681 |
| 2k | 13.3 | 35.8 | 291 | 827 |
| 4k | 13.1 | 33.4 | 274 | 638 |
| 8k | 12.6 | 20.1 (large variance, +-14) | 246 | 513 |

Stock figures are the range over the four sizes. Overall that is about 2.7x decode and 2.3-2.8x prefill. The same build with the GDN layer kept off the GPU (`Q4M_GPU_GDN=0`) gives decode 33.1 / 33.4 / 30.7 / 21.2 tok/s and prefill 696 / 841 / 691 / 556 tok/s at 1k/2k/4k/8k. The 8k decode number is noisy; do not read much into the difference between the two.

How decode at 1k got there, step by step:

| Step | Decode tok/s at 1k |
|---|---|
| Stock FastFlowLM 1.0.17 | 13.2 |
| GPU routed experts (hot set in VRAM, LRU) | 15.5 |
| + shared expert and dense products on GPU | 27 |
| + hyper-connection mixers on GPU | 33.1 |
| + gated-delta-net (GDN) layer fully on GPU | 35.4 |

Prefetching the rows of the 21.7 GB n-gram (PLE) table saves 2.2 ms/token (35.6 to 33.3 ms/token) when that table is cold in the page cache.

Raw outputs are in `measurements/`, with the narrative in `measurements/E*-summary.md`. The benchmarks were taken with the author's private prompts; the public workload generator (`scripts/gen_workloads_public.py`) uses different, neutral ones, so your numbers will differ slightly. `flm bench` itself uses synthetic prompts of fixed length.

## How it works

```
 token in
    |
    v
 [ NPU ]  attention, norms, sparse-attention indexer (XDNA2, prebuilt xclbin kernels)
    |
    v   router runs on the host, picks 8 of 256 experts per layer
 [ host seam: expert call ]----------------------------------------------+
    |                                                                    |
    +--> [ GPU, RTX ]  hot routed experts (LRU cache in VRAM, 83-91% hit)|
    |                  shared expert, in/out projections, lm_head        |
    |                  hyper-connection mixers, whole GDN layer (opt.)   |
    |                                                                    |
    +--> [ CPU, AVX512-VNNI ]  cold routed experts (cache misses)        |
                         ^                                               |
                         |  mmap                                         |
                    [ NVMe SSD ]  model.q4nx (15.7 GB), n-gram table (21.7 GB)
```

- Prefill (batch of at least `Q4M_GPU_BATCH_MIN` tokens): routed experts are streamed through the GPU through pinned staging buffers.
- Decode: hot experts live in a VRAM cache with LRU eviction. Static hot-expert sets did not work, LRU does. Cache misses are computed on the CPU as before.
- The GDN layers can run as one GPU graph with the delta state and convolution ring resident in VRAM. The state is synced to the host before anything on the host reads it (prefix-cache snapshots, VRAM release).
- All GPU memory is released after `Q4M_GPU_IDLE_S` seconds without requests and re-created lazily; the NPU/CPU path answers in the meantime.

## Requirements

Tested only on this setup:

- ASUS TUF A16: Ryzen AI 9 HX 370 (XDNA2 NPU, AVX512-VNNI CPU), 31 GB RAM, RTX 4060 Laptop 8 GB, NVMe.
- Fedora 44, kernel 7.2, CUDA 13.4, gcc 16, amdxdna driver and XRT as needed by FastFlowLM.
- FastFlowLM 1.0.17 built from source (we use a private copy of the install, the system install is never modified).
- Model files from `flm pull qwen4-lowmem:35b-a3b` (about 15.7 GB, plus the 21.7 GB n-gram table).
- About 6.2 GB of free VRAM while the executor is active (about 7.0 GB observed in use), and enough free RAM: see "Memory footprint".

## Quick start

Full details are in `docs/BUILD.md`. Short version:

```
scripts/preflight.sh                 # read-only: RAM, VRAM, NPU, loaded models
scripts/setup.sh                     # fetch the two pinned upstreams into vendor/, apply the patch to a copy in build/, build the CUDA module and the patched engine library
                                     #   (scripts/setup.sh --no-build only fetches and patches; the CUDA build takes a lot of CPU and several minutes)

# private install copy: never overwrite the system FastFlowLM
cp -a ~/.local/opt/flm-1.0.17 build/flm-private
cp build/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/lib/libqwen4_moe_npu.so build/flm-private/lib64/

Q4M_GPU_LIB=$PWD/build/gpu/libq4m_cuda_moe.so Q4M_GPU_BATCH_MIN=512 Q4M_GPU_GDN=1 \
LD_LIBRARY_PATH=$PWD/build/gpu/ggml/src:$PWD/build/gpu/ggml/src/ggml-cuda \
  build/flm-private/flm-run.sh serve --port 52625 --ctx-len 32768
```

The NPU is single-tenant: stop any other FastFlowLM server before starting this one.

### Environment variables

All are read by `gpu/q4m_cuda_moe.cpp`, `engine/qwen4_moe_gpu.hpp` or the patch.

| Variable | Default in code | Meaning |
|---|---|---|
| `Q4M_GPU_LIB` | unset | Path to `libq4m_cuda_moe.so`. Unset means the whole GPU path is off. |
| `Q4M_GPU_BATCH_MIN` | 128 (we use 512) | Minimum batch size for the streaming prefill path. |
| `Q4M_GPU_CACHE_MB` | 3000 (4500 if dense is off) | VRAM for the decode expert cache. |
| `Q4M_GPU_PROMOTE` | 2 | Expert promotions into the cache per layer per token. |
| `Q4M_GPU_DENSE` | 1 | 0 keeps in/out projections and lm_head on the NPU. |
| `Q4M_GPU_HC` | 1 | 0 keeps hyper-connection mixers on the NPU. |
| `Q4M_GPU_GDN` | 0 (the deploy unit sets 1) | 1 runs the gated-delta-net layer fully on the GPU. |
| `Q4M_GPU_IDLE_S` | 120 | Seconds idle before VRAM is released. 0 or less: never release. |
| `Q4M_GPU_WARM` | 0 | Pre-warm the expert cache. No measured gain in the real stack. |
| `Q4M_GPU_PINNED_UPLOAD` | unset | Use a pinned upload buffer. Slower in our tests (`measurements/E3/sweep-*.txt`). |
| `Q4M_GPU_VERBOSE` | unset | Print GPU statistics. |
| `Q4M_PLE_PREFETCH` | 1 | 0 disables the n-gram table row prefetch. |

A few debug switches also exist (`Q4M_GPU_SPIN`, `Q4M_GPU_UPLOAD_THREADS`, `Q4M_GPU_NO_SHARED`, `Q4M_ROUTE_TRACE`, `Q4M_MOE_DUMP_DIR`); read the source for those.

### Service

`deploy/flm-serve-gpu.service` is a systemd user unit template. It points at a path inside a checkout of this repository (`%h/projects/npu-gpu-lab`); edit `WorkingDirectory`, `Environment` and `ExecStart` to match where you put it before use. It is not installed by any script. It binds `0.0.0.0` with open CORS; change that if the machine is on an untrusted network.

## Validation

Speed claims come from `flm bench` on the patched build. Correctness is checked separately, so a faster path that silently changes the output would show up:

- Teacher-forced logits. The same token sequence is fed to the stock NPU+CPU path and to the GPU path; we compare the logits per position (`scripts/compare_logits.py`) and the negative log-likelihood of the actual next token (`scripts/nll_compare.py`). On five workloads (chat, code edit, reasoning, long-context QA, tool JSON) top-1 agreement is 92.1-97.7 percent and the NLL difference is between -0.010 and +0.011 nats/token (`measurements/E3/check-npu-gdn.txt`).
- Multi-turn server test (`scripts/run_e6_multiturn.sh`): three turns with prefix-cache snapshots and a VRAM release and re-init between turn 2 and 3, GDN on and off, temperature 0. Output is coherent in both modes (`measurements/E6/multiturn-*.json`). This is a manual read of the answers, not an automated equivalence test.
- 92-98 percent top-1 agreement is not bit-exactness: GPU and CPU quantised kernels round differently.

## Memory footprint

Measured with `scripts/measure_memory.sh` on the machine above (`measurements/E6/memory-idle.txt`):

- System RAM used: about +5.8 GB once the model is loaded. The process itself has only 0.7 GB of anonymous memory; the rest is NPU/XRT buffers.
- Page cache: up to about 20 GB, because the 15.7 GB model and the 21.7 GB n-gram table are mmapped. It is reclaimable, but cold reads come from the SSD.
- VRAM: about 7.0 GB while active; about 374 MiB after the idle timeout. The next request re-initialises the GPU part lazily, and the NPU/CPU path serves at about 13 tok/s until it is back.

On a 31 GB machine that is also running a desktop and other work, free RAM gets tight. Check with `scripts/preflight.sh` before loading.

## Limitations and negative results

Scope:

- Tested only on the setup in "Requirements"; see "Will it work on my machine?" for what we expect elsewhere. The CUDA architecture defaults to 89 and can be changed with `CUDA_ARCH=<arch> scripts/setup.sh`. Other models and other NPUs are out of scope.
- The patch targets one FastFlowLM commit. Newer upstream versions will need the patch rebased.

Things that did not work or did not pay off:

- DFlash2 speculative decoding does not beat plain decode here: verifying 8 rows runs on the host and takes 235-250 ms (`measurements/E5-summary.md`).
- The GDN layer on GPU saves about 2.2 ms/token, not the 4-6 ms we had estimated.
- Attention core on GPU was judged not worth it (at most 3 ms/token) and was not built.
- Static hot-expert sets fail because routing drifts; an LRU cache works (83-91 percent hit rate).
- Pinned upload and cache warm-up gave no gain in the real stack, so both are off by default.
- 8k decode is slow and highly variable (20.1 +-14 tok/s); we did not find out why.
- Italian chat was the least stable workload in the quality check (+0.018 nats in an earlier run).

## Repository layout

```
README.md, NOTICE.md, LICENSE
patches/        qwen4-moe-gpu.patch (diff against FastFlowLM) and its README
engine/         qwen4_moe_gpu.hpp, copied next to the engine sources by apply_patches.sh
gpu/            CUDA module, host harness, GDN test, CMakeLists.txt
scripts/        setup, patching, builds, benchmarks, quality checks, workload generation
docs/           BUILD.md, engine map, measurements notes, prior art, CUDA IQ-format notes, LICENSING.md
measurements/   result summaries and the final bench/check/memory outputs
deploy/         systemd user unit template
```

## Reproducing the benchmarks

1. Build as in `docs/BUILD.md` and create `build/flm-private`.
2. `scripts/bench_final.sh`: `flm bench` with GDN on and off, output to `measurements/E6/bench-gdn{0,1}.txt`.
3. `scripts/ab_env.sh VAR`: A/B one environment switch on the harness decode path.
4. `scripts/measure_memory.sh`: RAM/VRAM in four phases (idle release included).
5. Quality: generate workloads with `scripts/gen_workloads_public.py` against a running server, tokenise them with `scripts/make_ids.py`, then run `scripts/run_e3b_check_npu.sh` and `scripts/run_e6_check_gdn.sh`. These write into `measurements/`, so move the existing files first if you want to keep them.

Heavy scripts load a 36 GB package and occupy the NPU, GPU and most of the RAM. Run `scripts/preflight.sh` first and do not run them on a machine you are using.

## License

Our code, scripts, docs and measurements are CC0-1.0 (`LICENSE`). Third-party parts are not included and keep their own licenses:

| Part | License | Included here |
|---|---|---|
| FastFlowLM engine, CLI, NPU kernels | MIT, (c) 2026 Advanced Micro Devices, Inc. | no (only context lines inside our patch) |
| ggml / llama.cpp | MIT, (c) The ggml authors | no, fetched at the pinned commit |
| Qwen4-35B-A3B weights, q4nx repack, DFlash2 draft | per their model cards (Apache-2.0 as far as we saw; check yours) | no |

Details and the MIT text are in `NOTICE.md`; the reasoning is in `docs/LICENSING.md`. Anything you build from the patched tree is subject to MIT for the upstream parts.

## Credits

- FastFlowLM (AMD) for the NPU engine, kernels and model packaging. Powered by FastFlowLM.
- ggml / llama.cpp for the CUDA kernels used unmodified for the expert math.
- The Qwen team for the model.
