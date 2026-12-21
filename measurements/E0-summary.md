# E0: Qwen4-35B-A3B-lowmem baseline on THIS PC (measured 2026-12-21)

Setup: FLM 1.0.17, `flm bench qwen4-lowmem:35b-a3b -c 8192 --bench-iterations 3`, performance power mode, flm-serve stopped,
nothing else heavy running (preflight: MemAvailable 20.8 GB). Cold = model files evicted from page cache (fadvise DONTNEED) before the run.
Raw: `measurements/E0-20261221-094830/` (bench-cold.txt, bench-warm.txt, ram.csv, log.txt, preflight.txt). Mean +- std of 3 iterations.

| context | TTFT cold (s) | prefill cold (tok/s) | decode cold (tok/s) | TTFT warm (s) | prefill warm | decode warm |
|---|---|---|---|---|---|---|
| 1k | 3.58 | 277 | 13.2 | 3.55 | 279 | 12.6 |
| 2k | 6.74 | 291 | 13.3 | 6.90 | 284 | 13.3 |
| 4k | 14.2 | 274 | 13.1 | 14.5 | 268 | 13.0 |
| 8k | 31.9 | 246 | 12.6 | 29.7 | 262 | 12.3 |

RAM during both runs: MemAvailable mean 15.7 GB, minimum 15.3 GB (samples every 2 s); load1 peaked at 16 (CPU experts use all cores).

## What it says
- Prefill is FLAT at ~250-290 tok/s from 1k to 8k: it is CPU-expert-bound, not attention-bound. 8k prompt = ~30 s.
- Decode ~13 tok/s, slowly falling with context (13.2 -> 12.3).
- Cold vs warm differs by < 5%: with 21 GB free the page cache refills fast; the cold penalty AMD describes (11-12 tok/s first answer) was not visible in the bench.
- The machine stays usable memory-wise (never below 15 GB available).
- **GATE E0 passed:** prefill 270 < 400 and decode 13 < 14, so the GPU has room in both phases.
- Targets derived from it: prefill > 800 tok/s (3x) is the E2 gate; decode +15% = > 15 tok/s.
