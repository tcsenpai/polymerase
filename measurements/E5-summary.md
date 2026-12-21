# E5: DFlash 2 speculative decoding on the NPU+GPU frankenstein (2026-12-21)

Verdict: **gate failed, not integrated.** Plain decode with GPU dense+hc is already 31-33 tok/s; speculation does not beat it here.

## Setup
- Draft: FastFlowLM/Qwen4-35B-A3B-DFlash2-NPU2 (103 MB `dflash_weight.q4nx`), `q4m_run --spec N --draft models/dflash2` (N = tokens to generate; block is 8).
- `--verify verify.xclbin` is NOT usable: `npu_verify8` needs NPU-resident experts, the lowmem model keeps them on the host (throws "routed down experts run on host"). Verify of the 8 rows therefore runs on the host path.
- Script: `scripts/run_spec.sh`; raw: `measurements/E5/spec-128.txt`, `prof-verify8-reasoning.txt`.

## Measured (128 new tokens, greedy)
| workload | acceptance (tok/cycle) | verify CPU: ms/cycle -> tok/s | verify via GPU batch path: ms/cycle -> tok/s |
|---|---|---|---|
| chat_it | 2.15 | 271 -> 7.9 | 1004 -> 2.8 |
| code_edit | 5.65 | 292 -> 19.3 | 1003 -> 4.3 |
| reasoning | 4.92 | 274 -> 18.0 | 987 -> 4.5 |
Plain decode for comparison: 31-33 tok/s.

- Acceptance is good on code/reasoning (4.9-5.7), poor on chat (2.15).
- forward(8) = 235-250 ms on CPU. The GPU batch path (Q4M_GPU_BATCH_MIN=8) is ~960 ms: it streams every needed expert per layer like prefill.
- Profile of an 8-row pass (host): moe_mm ~120-200 ms, hc_mm ~64, attn/gdn ~57, gd_in ~25, gd_out ~12.

## Why it is not worth it (estimate)
Break-even needs a cycle <= ~150 ms at acceptance 5. With draft 22 + lm_head 12 that leaves ~115 ms for forward(8). Moving hc, dense and MoE (hot experts on GPU) to 8-row GPU kernels would give ~130 ms (estimate): 30-34 tok/s on code, ~0 gain, and a loss on chat. Large engineering cost for roughly zero. AMD's 1.6-3.7x is relative to a 15 tok/s base with NPU-resident experts; our base moved to 33.
Revisit only if: experts become NPU-resident (more RAM) or a multi-row GPU path for dense/hc/MoE exists for other reasons.

## E5b: PLE row prefetch (patch 0004) — kept
Decode profile showed `ple` 3.3 ms + `ple_wait` 2.6-3.3 ms/token: the n-gram table is a 21.7 GB mmapped GGUF, 16 random row reads per token, page-faulted one by one (`ple_table::prefetch` existed but was never called in decode).
Fix: `madvise(WILLNEED)` on the 16 rows before gathering (env `Q4M_PLE_PREFETCH=0` disables). `ple` 3.3 -> 0.6-0.8 ms.
A/B (`scripts/ab_ple.sh`, chat_it 300 tokens, table evicted with posix_fadvise DONTNEED before each run, GPU dense+hc on, 3 rounds):
OFF 35.6 / 35.8 / 35.9 ms/token, ON 33.3 / 34.2 / 33.5 -> about -2.2 ms (-6%). With a warm cache (same prompt repeated) no difference (33.0 vs 32.8): the win is for unseen n-grams, i.e. real chats.
Files: `measurements/E5/ab-ple-cold.txt`, `ab-ple-1.txt` (warm, shows no effect).

## Where the decode time is now (chat_it, ms/token, host prof, before PLE fix)
attn/gdn 12.0 (gd_in 4.1 + gd_out 1.9 are waits on the GPU dense products, gd_delta 2.5-2.9, at_core 0.8), moe 12.3, hc mixers 5.5 (mix_a 3.2 + mix_f 2.3), ple 3.3 (now ~0.7), sum 33.3.

## Next (item 4, not started): GDN layer fully on GPU
ggml already ships the CUDA op (`gated-delta-net-mma.cu`). Plan: keep the delta state + conv ring of the 30 linear-attn layers in VRAM (~60 MB, estimate) during decode, run in_proj -> conv -> delta -> gate -> out_proj as ONE graph per layer (one sync instead of two, plus gd_delta 2.5 ms and gd_conv). Estimated gain 4-6 ms/token (estimate, not measured). Risks: state hand-off host<->GPU at prefill->decode boundary, parity vs NPU path, fallback. Gate: >=3 ms measured in q4m_run, quality check unchanged.
