# Licensing research for publishing npu-gpu-lab

_Research notes written while preparing the release; the result is in `NOTICE.md` and `LICENSE`. This is not legal advice._

Not legal advice. Facts were checked on 2026-12-21 against the local clones, the FLM install in `~/.local/opt/flm-1.0.17`, and upstream web pages. Anything not verified is marked **unverified**.

## 0. Summary

- Everything we depend on is permissive: FastFlowLM = MIT, ggml/llama.cpp = MIT, Qwen4-35B-A3B = Apache-2.0, FastFlowLM q4nx repacks = Apache-2.0, DFlash2 draft = Apache-2.0.
- Our own code can be released as CC0-1.0 (or Unlicense/MIT/Apache-2.0). Recommended: **CC0-1.0 for own code, with upstream-derived patches kept under MIT** (see 5).
- Publish diffs + new files only. Do not publish model files, `.xclbin`, `vendor/`, `build/`, `models/`.
- Weak spot: upstream has **no root LICENSE file** (only README + `THIRD_PARTY_NOTICES.txt`) and the engine files carry an "All rights reserved" header without SPDX line (see 2).

## 1. FastFlowLM license

Evidence:
- Local clone `vendor/FastFlowLM`: HEAD `b423263dee562b73f7cb2d128f50c90cce482461`, 2026-12-21 04:51 UTC, "Add muse-glimmer1.5-dflash2:30b ... (#1609)". `origin` = `https://github.com/FastFlowLM/FastFlowLM` (the repo has moved to **https://github.com/ROCm/FastFlowLM**; README says "FLM is now part of ROCm (v1.0.0)", 08/11/2026).
- No `LICENSE*`/`COPYING` at the repo root, locally (find depth 3 outside third_party) and upstream (`raw.githubusercontent.com/FastFlowLM/FastFlowLM/main/LICENSE` and `LICENSE_BINARY.txt` -> 404).
- README "License" section (local == upstream ROCm page): "All of FastFlowLM is open-source under the MIT License: orchestration code, CLI tools and the NPU kernels." and "The FastFlowLM developer kit in `flm-dev-kit/` (NPU engine and kernel sources, the Q4NX converter, and the prebuilt aiebu libraries the engines link) is open-source under the MIT License. Files that carry their own license line, such as code derived from mlir-aie, keep that license."
- `THIRD_PARTY_NOTICES.txt` (top): "FastFlowLM (flm), including the NPU kernel binaries (.xclbin) and prebuilt NPU engine libraries, is licensed under the MIT License: ... Copyright (c) 2026 Advanced Micro Devices, Inc." Same sentence on `flm-dev-kit/`. The upstream `main` file matches the local one at the points checked (same header, MIT text, 51 components); the local file is **byte-identical** to the copy shipped in `~/.local/opt/flm-1.0.17/THIRD_PARTY_NOTICES.txt` (diff empty). A full diff of local HEAD vs current upstream main was not done (unverified beyond the header and README).
- Attribution request (README): "Please acknowledge FastFlowLM in your README/project page (or product) as follows: `Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)`". It is phrased as a request, not an MIT condition. Cheap to honor; do it.
- No commercial thresholds, no redistribution limits found for the code/kernels (older FLM versions had a non-commercial-over-threshold binary license; not present in the current files — historic terms **unverified**).

Per component:
| Component | License | Source |
|---|---|---|
| FLM source, CLI, orchestration | MIT (c) 2026 AMD | README, THIRD_PARTY_NOTICES |
| NPU kernels / `.xclbin`, prebuilt engine libs | MIT (stated explicitly) | THIRD_PARTY_NOTICES |
| `flm-dev-kit/` | MIT; files with own SPDX line (mlir-aie derived: Apache-2.0 WITH LLVM-exception) keep it | README, THIRD_PARTY_NOTICES |
| q4nx repack `FastFlowLM/Qwen4-35B-A3B-NPU2` | Apache-2.0 ("the same as the base model"); front matter `license: apache-2.0`, `license_link: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE` | HF README |
| DFlash2 draft `FastFlowLM/Qwen4-35B-A3B-DFlash2-NPU2` | Apache-2.0 (`LICENSE` in repo), same as upstream draft `RadixArk/Qwen4-35B-A3B-Dflash2` (`license: apache-2.0`, pinned rev `162f0a55`) | HF cards |
| Base `Qwen/Qwen4-35B-A3B` | Apache-2.0 (`license: apache-2.0` front matter) | HF README |
| imatrix/n-gram embedding from unsloth | Apache-2.0 per card | HF card |

Apache-2.0 for weights requires: keep license + notices, state changes, no trademark use. The Apache-2.0 patent grant covers weights contributors.

## 2. Is `qwen4_moe_npu` covered by MIT despite the header?

Header of every file in `flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu/` (44 files, one `Copyright` line each, **no SPDX line in any**): `// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.` / `// Portions of this file consist of AI-generated content.`

Assessment: the repo-level statements (README + THIRD_PARTY_NOTICES: "NPU engine sources ... licensed under the MIT License", Copyright 2026 AMD) are an explicit grant covering `flm-dev-kit/`, and "All rights reserved" is a legacy phrase that does not by itself negate a grant. So the files are MIT-licensed **in the reasonable reading**, but it is ambiguous in form: no LICENSE file, no per-file SPDX, and the header lacks the MIT permission text. A conservative reader could argue per-file notice conflicts. Mitigations: (a) pin the commit, (b) quote the README/THIRD_PARTY_NOTICES text in our NOTICE, (c) optionally open an upstream issue asking for a root `LICENSE` file / SPDX headers. AI-generated portions: copyrightability of those is uncertain; irrelevant to our grant since AMD licenses whatever rights it holds. Status: **ambiguous but low risk**.

## 3. Publishing our patches

- `patches/0001..0004` (~430 lines) are unified diffs of MIT-licensed files. A diff contains the upstream context lines and is a derivative work of them (at least the context/removed lines); the part we wrote (added lines) is ours. MIT permits "use, copy, modify, merge, publish, distribute" provided the copyright and permission notice are included in "all copies or substantial portions".
- Therefore: publishing patches is allowed. Ship upstream's MIT text + `Copyright (c) 2026 Advanced Micro Devices, Inc.` in the repo (NOTICE / `patches/README.md`) and say the patches apply to upstream files under MIT. Our added lines can be offered under CC0 *or* MIT; simplest and safest: state "patches/ is licensed under the same terms as the files they modify (MIT, AMD); our added lines are additionally dedicated to the public domain via CC0 where legally possible".
- New file `qwen4_moe_gpu.hpp` (ours entirely, not derived) can be CC0. If it includes code copied from upstream files, treat those parts as MIT.
- Recommendation (agree): publish only diffs + our new files; pin upstream commit `b423263dee562b73f7cb2d128f50c90cce482461` (or the commit the patches were made against: **verify before release that the 4 patches apply cleanly to it**); provide `scripts/apply_patches.sh` that clones `https://github.com/ROCm/FastFlowLM`, checks out the commit, and runs `git apply`. Do not vendor upstream files. Patch headers in this repo currently start at `--- a/qwen4_moe_forward.cpp` (no `FLM_DLL/detail/...` prefix); the apply script must use `-p0`/`cd` into the right dir, or the patches should be re-rooted.

## 4. ggml / llama.cpp

- `vendor/llama.cpp/LICENSE`: "MIT License / Copyright (c) 2023-2026 The ggml authors". `licenses/` has `LICENSE-jsonhpp`, `LICENSE-shaderc`, etc. (more may exist; list was cut at 10 entries).
- Obligation: keep the copyright and permission notice in all copies or substantial portions (source and binary-redistribution notices). Linking/using ggml in our `gpu/` code imposes nothing else (no copyleft).

## 5. License choice for our own code (gpu/, scripts/, docs, measurements)

| | CC0-1.0 | Unlicense | MIT | Apache-2.0 |
|---|---|---|---|---|
| Public-domain intent | yes, closest | yes | no (attribution) | no |
| Fallback license if PD dedication invalid (e.g. Italy) | **yes, built in** (irrevocable, royalty-free license) | weak/less clear fallback | n/a | n/a |
| Patent grant | explicitly **no** patent license | none | none (implied only) | explicit grant + retaliation |
| OSI-approved | no (CC0 not OSI-approved, due to patent clause) | yes | yes | yes |
| Fits with MIT upstream | yes | yes | yes | yes (one-way into Apache) |

Italy: economic rights can be licensed or transferred, but moral rights (paternity, integrity, L. 633/1941) cannot be waived; a pure "public domain" declaration may not be fully effective, hence CC0's fallback license is the best fit for "as open as possible". Moral rights remain only a right of attribution/integrity, which is unrelated to downstream usability.
- Patents: none of the above matter unless the author holds patents; CC0 states patents are not licensed. If a patent grant is wanted, use Apache-2.0 (but it is then not "public domain").
- CC0 on software is accepted by many but not OSI-approved; if OSI approval or corporate acceptance matters, use MIT-0 / 0BSD / Apache-2.0 instead. Recommendation: **CC0-1.0** (primary), or MIT-0 if OSI-approved no-attribution is wanted. Not Unlicense.
- Compatibility: own CC0 files and MIT patch files can live in one repo; license is per-file/per-directory, not viral. Own files must not contain copied upstream code (e.g. `gpu/` pieces that copy ggml or FLM routines): check for it; those parts stay MIT.

Recommended layout:
```
LICENSE            CC0-1.0 text, scope: everything not listed in NOTICE
NOTICE.md          third parties: FastFlowLM (MIT, (c) 2026 AMD, README + THIRD_PARTY_NOTICES quote, commit hash),
                   ggml/llama.cpp (MIT, (c) 2023-2026 The ggml authors), Qwen/FastFlowLM/RadixArk models (Apache-2.0, not redistributed)
patches/README.md  "These patches modify FastFlowLM (MIT, (c) 2026 AMD); applies to commit <hash>; upstream license applies to the patched code"
patches/LICENSE-FastFlowLM-MIT.txt  MIT text copied from THIRD_PARTY_NOTICES
gpu/ scripts/ docs/ measurements/   own (CC0)
```

## 6. Do NOT redistribute; reference instead

- `model.q4nx`, engram `Qwen4-35B-A3B-engram-Q8_0.gguf_file`, `vision_weight.q4nx` (HF `FastFlowLM/Qwen4-35B-A3B-NPU2`, 45 GB), `dflash_weight.q4nx` (HF `FastFlowLM/Qwen4-35B-A3B-DFlash2-NPU2`, `models/dflash2/`), base Qwen weights, `.xclbin` kernels (`~/.local/opt/flm-1.0.17/xclbins/*`), FLM binaries/libs (`flm`, `lib/`, `build/flm-private`), `vendor/`, `vendor/llama.tgz`, `build/`, `models/`, `traces/*.jsonl` if derived from private prompts (check content), `bench_*.csv` (already in `.gitignore`).
- Legally they are redistributable under MIT/Apache-2.0 with notices, but size (22-45 GB) and a clean provenance make linking better. Instructions: `flm pull qwen4:35b-a3b` and `flm pull qwen4-dflash2:35b-a3b` (needs FLM >= v1.0.16/1.0.17), or `hf download FastFlowLM/Qwen4-35B-A3B-NPU2`; install FLM from https://github.com/ROCm/FastFlowLM/releases (v1.0.17 used here); state the tested version.
- Our docs/measurements contain numbers and quotes from these — fine; avoid pasting large verbatim upstream text.

