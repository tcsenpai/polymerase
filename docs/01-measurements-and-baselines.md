# 01 Measurements and baselines

## Measured on this machine (2026-12-21, FLM 1.0.16 via flm-serve :52625, temp 0)
| model | prompt tok | prefill tok/s | decode tok/s | note |
|---|---|---|---|---|
| llama3.2:1b | 43 | 130 | 66-76 | tiny prompt: overhead dominated |
| llama3.2:1b | 1786 | 2169 | 62.6 | |
| deepseek-r1:8b (Llama arch, Q4_1) | 1755 | 428 | 10.6 | TTFT 4.1 s |
| deepseek-r1:8b | 4365 | 411 | 9.9 | TTFT 10.6 s |
Lesson: NPU prefill must be measured at realistic length; a 43-token prompt gave a wrong conclusion earlier.

## Published numbers for the target (AMD docs in vendor/FastFlowLM/docs/docs/benchmarks/qwen4_results.md)
| machine | prefill 2k | decode | note |
|---|---|---|---|
| Strix Halo (395) lowmem | 414 tok/s | 15.1 | CPU experts |
| Strix Halo full qwen4:35b-a3b | 1180 | 14.8 | 22.2 GB pinned for NPU: does NOT fit here |
| Krackan 24 GB lowmem, -c 8192 | 148-160 | 13.5-14.2 | 8k prompt = 53 s; competing CPU load -> 6-8 tok/s |
Cold start: first answer 11-12 tok/s, 20 GB NVMe read. Needs ~16 GB MemAvailable for full speed; 10-12 GB works slower.
**This machine (HX370, 12C) has NOT been benchmarked on Qwen4 yet.** That is experiment E0.

## Not measured, estimates only (do not quote as facts)
- 4060 8B Q4 decode ~45 tok/s (256 GB/s / 4.9 GB, theoretical ceiling ~52).
- 4060 8B Q4 prefill ~2-3k tok/s (memory).
- PCIe host->GPU ~22-40 GB/s (reported by tierstream on another rig).

## Reported by the author (test by another session, 2026-12-21; NOT re-measured by me)
FLM upgraded to **1.0.17** (built from source; XRT libs copied from 1.0.16; `flm-serve` now runs `~/.local/opt/flm-1.0.17/flm-run.sh`;
rollback = restore `~/.config/systemd/user/flm-serve.service.bak-1016` + restart). Live check by me: service active, version 1.0.17,
`qwen4-lowmem:35b-a3b` loaded, MemAvailable 15.7 GB with the model resident.
| model | decode | prefill | RAM | note |
|---|---|---|---|---|
| Qwen4-35B-A3B lowmem (our target) | 12.2 (cold load 8.3 s), 12.8 at 4k | ~240 tok/s | ~4 GB NPU (+4.7 GB KV at 32k) | KL vs BF16 0.88 (full: 0.37) |
| Qwen4-35B-A3B full | 10.7 | n/a | peak 30 of 31 GB | blocks the PC: do not use |
| Inkling-2 Mini (26B, 3.4B active) | 11.4 (15.9 with DFlash) | 500-680 | ~13-14 GB | always thinks; DFlash gain lost past 4k |
| Gemma4-26B-A4B | 17.2 (card, Halo, not this PC) | n/a | peak 19.8 GB | not downloaded/measured |
| Flint-v1.1 (40B, 2.5B active) | 20.8 (card, Halo) | n/a | ~22 GB pinned | borderline here |
Consequence for the project: this PC's lowmem decode (12.2-12.8) is BELOW the published 14-15, and prefill ~240 tok/s (8k prompt ~ 34 s).
The CPU experts are the ceiling in both phases: that is exactly the room a GPU executor can use. E0 is therefore partly answered;
a clean cold/warm run with RAM logging is still needed for the record.

## E0 (measured by me, 2026-12-21): see `measurements/E0-summary.md`
qwen4-lowmem on this PC: prefill 246-291 tok/s (flat 1k-8k), decode 12.3-13.3 tok/s, TTFT 3.6 s at 1k, 14 s at 4k, 30 s at 8k,
MemAvailable never below 15.3 GB. Cold ~ warm. Gate E0 passed.
