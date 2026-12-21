# Third-party notices

This project is **unofficial**. It is not affiliated with, endorsed by or sponsored by AMD, FastFlowLM, Alibaba/Qwen or the ggml authors.
"Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)" - this project builds on it and asks nothing more than that you keep that credit.

## What is ours, what is not
| Part | Origin | License |
|---|---|---|
| `gpu/`, `engine/`, `scripts/`, `docs/`, `measurements/` | this project | CC0-1.0 (`LICENSE`) |
| `patches/qwen4-moe-gpu.patch` | diff against FastFlowLM source (MIT) | our changed lines: CC0-1.0; the context lines are FastFlowLM's and stay MIT, see `patches/README.md` |
| FastFlowLM engine, CLI, NPU kernels (`.xclbin`) | https://github.com/ROCm/FastFlowLM (moved from FastFlowLM/FastFlowLM) | MIT, Copyright (c) 2026 Advanced Micro Devices, Inc. **Not included.** Pinned commit: `b423263dee562b73f7cb2d128f50c90cce482461` |
| ggml (CUDA backend, gated delta net op) | https://github.com/ggml-org/llama.cpp | MIT, Copyright (c) 2023-2026 The ggml authors. **Not included;** built from your own checkout (see `docs/BUILD.md`) |
| Qwen4-35B-A3B weights, FastFlowLM `q4nx` repack, DFlash2 draft | HuggingFace (`FastFlowLM/...`) | Apache-2.0 per their model cards (verify the card of the file you download). **Not included.** |

## Not redistributed on purpose
Model weights (`model.q4nx`, the n-gram/engram `.gguf_file`, DFlash2), the NPU kernels, the FastFlowLM binaries and any build output.
Get them with `flm pull qwen4:35b-a3b` (and `flm pull qwen4-dflash2:35b-a3b` for the draft), or with `hf download`.

## FastFlowLM MIT text (applies to the FastFlowLM code our patch touches)
MIT License - Copyright (c) 2026 Advanced Micro Devices, Inc.
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
(Source: FastFlowLM THIRD_PARTY_NOTICES.txt at the pinned commit. Files there that carry their own license line, e.g. mlir-aie derived, keep it.)
